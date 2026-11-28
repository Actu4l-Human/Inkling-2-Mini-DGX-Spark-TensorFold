#!/usr/bin/env python3
"""Live validation report for a specific served checkpoint and engine build.
Quick: readiness, exactness, prompt reuse, 32K retrieval, framed budgets, vision, JSON and tool calls.
Full: adds 24K exactness, 200K retrieval, agent throughput, multi-seed reasoning and sandboxed code tests.
No automatic promotion or rollback. Explicit skips and unverified checks remain visible in the report."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode=True
import client
import bench_agents as B
import needle
import agent_checks as A
import codecheck
import reasoning_sweep

HERE=Path(__file__).resolve().parent

def subprocess_check(name,args,timeout=3600):
    proc=subprocess.run([sys.executable,str(HERE/name),*args],capture_output=True,text=True,timeout=timeout)
    print(proc.stdout,end="",flush=True)
    if proc.stderr:
        print(proc.stderr,end="",file=sys.stderr,flush=True)
    return {"status":{0:"PASS",1:"FAIL",2:"ERROR",3:"UNCHECKED"}.get(proc.returncode,"ERROR"),
            "exit":proc.returncode,"stdout":proc.stdout[-16000:],"stderr":proc.stderr[-4000:]}

def retrieval(size):
    row=needle.run_case(size)
    return {"status":"PASS" if row["found"] else "FAIL","result":row}

def throughput():
    matrix=B.run_matrix([1,2,4,8],[0,12000],2,4096,.2,0,1234)
    visible=all(all(n==row["streams"] for n in row["visible_answers"]) for row in matrix)
    return {"status":"PASS" if visible else "FAIL","matrix":matrix,"all_visible":visible}

def health():
    h=client.get_json("/health")
    m=client.get_json("/v1/models")
    return {"status":"PASS" if h.get("status")=="ok" and m.get("data") else "FAIL","health":h,"models":m}

def overall(checks):
    statuses=[c["status"] for c in checks.values()]
    if any(s in ("FAIL","ERROR") for s in statuses):
        return "FAIL"
    if any(s=="UNCHECKED" for s in statuses):
        return "UNCHECKED"
    if any(s=="SKIP" for s in statuses):
        return "PARTIAL"
    return "PASS" if statuses and all(s=="PASS" for s in statuses) else "UNCHECKED"

def compare(before,after):
    result={}
    for name,row in after["checks"].items():
        old=(before.get("checks") or {}).get(name)
        if old:
            result[name]={"previous_status":old.get("status"),"status":row.get("status"),
                          "previous_wall_s":old.get("wall_s"),"wall_s":row.get("wall_s")}
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",choices=["quick","full"],default="quick")
    p.add_argument("--output",default="validation/report.json")
    p.add_argument("--revision",default="unverified-local")
    p.add_argument("--patch-hash",default="unverified-local")
    p.add_argument("--image-id",default="unverified-local")
    p.add_argument("--tool-hash",default="unverified-local")
    p.add_argument("--baseline")
    p.add_argument("--skip-vision",action="store_true")
    p.add_argument("--skip-code",action="store_true")
    p.add_argument("--skip-budget",action="store_true")
    p.add_argument("--code-image",default=os.getenv("CODECHECK_IMAGE","python:3.12-alpine"))
    a=p.parse_args()
    report={"schema_version":1,"timestamp":datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "profile":a.profile,"revision":a.revision,"patch_hash":a.patch_hash,"image_id":a.image_id,
            "tool_hash":a.tool_hash,"checks":{},"status":"IN_PROGRESS"}
    B.atomic_json(a.output,report)
    def run(name,fn,skip=False):
        if skip:
            report["checks"][name]={"status":"SKIP","why":"explicit operator skip"}
            return
        print("\n=== "+name+" ===",flush=True)
        start=time.monotonic()
        try:
            row=fn()
        except Exception as exc:
            row={"status":"ERROR","why":(type(exc).__name__+": "+str(exc))[:1000]}
        row["wall_s"]=time.monotonic()-start
        report["checks"][name]=row
        print(name+": "+row["status"],flush=True)
        # Keep usable partial reports if a later GPU test is interrupted.
        report["status"]="IN_PROGRESS"
        B.atomic_json(a.output,report)

    run("health",health)
    if report["checks"]["health"]["status"]=="PASS":
        run("exact_short",lambda:subprocess_check("exact.py",["--max-tokens","512"]))
        run("exact_dspark_3k",lambda:subprocess_check("exact.py",["--pad","3k","--max-tokens","512"]))
        run("prompt_reuse",lambda:subprocess_check("prompt_reuse.py",["12000","3","--other"]))
        run("needle_32k",lambda:retrieval(32000))
        run("budget_short",lambda:A.check_budget(0),a.skip_budget)
        run("budget_long",lambda:A.check_budget(3000),a.skip_budget)
        run("vision",A.check_vision,a.skip_vision)
        run("strict_json",lambda:A.check_structure(0 if a.skip_budget else 64))
        run("tool_calls",lambda:A.check_tool(0 if a.skip_budget else 64))
        if a.profile=="full":
            run("exact_dspark_24k",lambda:subprocess_check("exact.py",["--pad","24k","--max-tokens","512"]))
            run("needle_200k",lambda:retrieval(200000))
            run("agent_throughput",throughput)
            run("reasoning_sweep",lambda:reasoning_sweep.run((.2,.4,.54,.6),(1234,4321,2026)))
            run("code_correctness",lambda:codecheck.run((.2,.4),(1234,4321),a.code_image),a.skip_code)
    report["status"]=overall(report["checks"])
    if a.baseline:
        try:
            report["comparison"]=compare(json.loads(Path(a.baseline).read_text()),report)
        except (OSError,ValueError) as exc:
            report["baseline_error"]=str(exc)
    B.atomic_json(a.output,report)
    print(f"\n{report['status']}: {a.output}",flush=True)
    return client.PASS if report["status"]=="PASS" else client.FAIL if report["status"]=="FAIL" else client.UNCHECKED

if __name__=="__main__":
    client.run(main)
