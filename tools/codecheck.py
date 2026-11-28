#!/usr/bin/env python3
"""Evaluate generated pure Python functions in a restricted, disposable Docker container.
No host execution, mounts, credentials, GPU, Docker socket or network. Docker shares the
host kernel; use a dedicated VM/rootless runtime for hostile-model testing."""
import argparse
import json
import os
import re
import selectors
import subprocess
import sys
import time
import uuid

sys.dont_write_bytecode=True
import client
import bench_agents as B

TASKS=[
    {"name":"merge_intervals","prompt":"Implement merge_intervals(intervals) in Python. Input is a list of [start,end] pairs with start <= end. Return a sorted list merging overlapping or touching closed intervals. Do not modify input. Return only Python code for the function.",
     "cases":[([[[3,5],[1,2],[2,4]]],[[1,5]]),([[]],[]),([[[1,1],[2,2]]],[[1,1],[2,2]]),([[[4,6],[1,2]]],[[1,2],[4,6]])]},
    {"name":"stable_unique","prompt":"Implement stable_unique(items) in Python. Input is a list of strings; remove duplicates, preserve first occurrence order and case, return a new list. Return only Python code for the function.",
     "cases":[([["a","b","a","A","b"]],["a","b","A"]),([[]],[]),([["","", "x",""]],["","x"]),([["z"]],["z"])]},
    {"name":"balanced","prompt":"Implement balanced(text) in Python. Return True if every (), [], {} bracket in the string is correctly matched and nested; ignore non-bracket characters. Return only Python code for the function.",
     "cases":[(["a([{}])"],True),(["([)]"],False),([""],True),(["x}"],False),(["(("],False)]},
]
HARNESS="""
import contextlib, json, os, sys
p=json.load(sys.stdin)
ns={"__name__":"candidate"}
with open(os.devnull,"w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
    exec(compile(p["code"],"<candidate>","exec"),ns)
    f=ns[p["name"]]
    results=[f(*args) for args in p["args"]]
print(json.dumps(results,allow_nan=False))
"""

def extract_code(text):
    blocks=re.findall(r"\x60\x60\x60(?:python|py)?[ \t]*\n(.*?)\x60\x60\x60",text,re.S|re.I)
    code=(blocks[0] if blocks else text).strip()
    if not code or len(code.encode())>65536:
        raise ValueError("no bounded candidate code")
    return code

def sandbox(code,name,args,image,timeout=20):
    # Exact local image only, no implicit pull. Default seccomp remains enabled.
    cname="inkling-codecheck-"+uuid.uuid4().hex
    cmd=["docker","run","--rm","-i","--name",cname,"--pull=never","--network=none",
         "--read-only","--cap-drop=ALL","--security-opt=no-new-privileges","--user=65534:65534",
         "--pids-limit=32","--memory=256m","--memory-swap=256m","--cpus=1",
         "--ulimit","nofile=128:128","--tmpfs","/tmp:rw,noexec,nosuid,nodev,size=16m",
         "--log-driver=none","--entrypoint","python3",image,"-I","-B","-c",HARNESS]
    payload=json.dumps({"code":code,"name":name,"args":args}).encode()
    # Bounded stdout, no candidate stderr or arbitrary host file writes. Kill and remove on timeout.
    proc=None
    try:
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
        deadline=time.monotonic()+timeout
        # Input is bounded to one small candidate and fixed test cases.
        assert proc.stdin is not None and proc.stdout is not None
        with selectors.DefaultSelector() as sel:
            os.set_blocking(proc.stdin.fileno(),False)
            os.set_blocking(proc.stdout.fileno(),False)
            sel.register(proc.stdin,selectors.EVENT_WRITE,"in")
            sel.register(proc.stdout,selectors.EVENT_READ,"out")
            at=0
            out=bytearray()
            while sel.get_map():
                remaining=deadline-time.monotonic()
                if remaining<=0:
                    raise TimeoutError("sandbox timeout")
                events=sel.select(remaining)
                if not events:
                    raise TimeoutError("sandbox timeout")
                for key,_ in events:
                    if key.data=="in":
                        try:
                            at+=os.write(key.fd,payload[at:])
                        except (BlockingIOError,BrokenPipeError):
                            if proc.poll() is None:
                                continue
                            at=len(payload)
                        if at==len(payload):
                            sel.unregister(key.fileobj); proc.stdin.close()
                    else:
                        try:
                            chunk=os.read(key.fd,4096)
                        except BlockingIOError:
                            continue
                        if not chunk:
                            sel.unregister(key.fileobj)
                        else:
                            out.extend(chunk)
                            if len(out)>65536:
                                raise ValueError("sandbox output limit")
            if proc.wait(timeout=max(.1,deadline-time.monotonic()))!=0:
                return {"status":"FAIL","why":"candidate/container exited nonzero"}
            try:
                result=json.loads(out)
            except ValueError:
                return {"status":"FAIL","why":"candidate did not return valid JSON"}
            return {"status":"PASS","results":result}
    except (OSError,ValueError,TimeoutError,subprocess.TimeoutExpired) as exc:
        return {"status":"FAIL","why":str(exc)}
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            try:
                subprocess.run(["docker","rm","-f",cname],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10,check=False)
            except (OSError,subprocess.TimeoutExpired):
                pass

def run(efforts=(.2,.4),seeds=(1234,),image="python:3.12-alpine"):
    if not image or image.startswith("-"):
        return {"status":"UNCHECKED","why":"invalid local sandbox image reference"}
    try:
        local=subprocess.run(["docker","image","inspect",image],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=15)
    except (OSError,subprocess.TimeoutExpired):
        return {"status":"UNCHECKED","why":"Docker is unavailable"}
    if local.returncode:
        return {"status":"UNCHECKED","why":"sandbox image absent; explicitly pull "+image+" first"}
    rows=[]
    for effort in efforts:
        for seed in seeds:
            for task in TASKS:
                r=client.chat([{"role":"user","content":task["prompt"]}],max_tokens=4096,thinking=True,
                              reasoning_effort=effort,temperature=.6,seed=seed)
                row=B.stats(r)
                row.update({"task":task["name"],"effort":effort,"seed":seed})
                try:
                    code=extract_code(r.content)
                    actual=sandbox(code,task["name"],[case[0] for case in task["cases"]],image)
                    expected=[case[1] for case in task["cases"]]
                    row["correct"]=(actual.get("status")=="PASS" and
                                    json.dumps(actual.get("results"),sort_keys=True)==json.dumps(expected,sort_keys=True))
                    row["sandbox"]=actual
                except ValueError as exc:
                    row.update({"correct":False,"why":str(exc)})
                rows.append(row)
                print(f"code {task['name']} effort={effort} seed={seed}: {'PASS' if row['correct'] else 'FAIL'}",flush=True)
    return {"status":"PASS" if all(r["correct"] for r in rows) else "FAIL",
            "correct":sum(r["correct"] for r in rows),"total":len(rows),"runs":rows,"image":image}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--efforts",default=".2,.4")
    p.add_argument("--seeds",default="1234",type=B.positive_list)
    p.add_argument("--image",default=os.getenv("CODECHECK_IMAGE","python:3.12-alpine"))
    p.add_argument("--json-out")
    a=p.parse_args()
    result=run(tuple(B.effort_value(x) for x in a.efforts.split(",")),a.seeds,a.image)
    if a.json_out:
        B.atomic_json(a.json_out,result)
    print(json.dumps({k:v for k,v in result.items() if k!="runs"},indent=2))
    return {"PASS":client.PASS,"FAIL":client.FAIL,"UNCHECKED":client.UNCHECKED}[result["status"]]

if __name__=="__main__":
    client.run(main)
