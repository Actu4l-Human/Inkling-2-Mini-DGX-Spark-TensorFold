#!/usr/bin/env python3
"""Live protocol regressions: budgets, synthetic PNG vision, strict JSON and inert tool calls."""
import base64
import json
import re
import struct
import sys
import zlib

sys.dont_write_bytecode=True
import client
import bench_agents as B

TASK="Write a Python thread-safe task queue with error handling and three unit tests."

def model_capability(name):
    listing=client.get_json("/v1/models")
    for model in listing.get("data",[]):
        if model.get("id")==client.model_id():
            return (model.get("capabilities") or {}).get(name)
    return None

def check_budget(pad=0, cap=128):
    if not model_capability("thinking_budget"):
        return {"status":"FAIL","why":"server does not advertise working thinking_budget"}
    prompt=TASK
    if pad:
        cpt=client.calibrate(client.sentence,7)[0]
        prompt=" ".join(client.filler_units(client.sentence,pad,53,cpt))+"\n\n"+prompt
    msg=[{"role":"user","content":prompt}]
    # Uncapped baseline shows whether this case actually needs the selected cap.
    baseline=client.chat(msg,max_tokens=4096,thinking=True,reasoning_effort="high",
                         thinking_budget=0,temperature=0.,seed=1234,draft=True)
    rows=[]
    for draft,stream in ((True,False),(False,False),(True,True)):
        r=client.chat(msg,max_tokens=4096,thinking=True,reasoning_effort="high",
                      thinking_budget=cap,temperature=0.,seed=1234,draft=draft,stream=stream)
        row=B.stats(r)
        row.update({"draft_requested":draft,"stream":stream,"token_sha":r.token_sha,
                    "draft_reported":r.tensorfold.get("drafts")})
        rows.append(row)
    before=B.stats(baseline)
    failed=any(r["reasoning_tokens"] is None or r["reasoning_tokens"]>cap or not r["answer_chars"] for r in rows)
    # The same greedy tokens must survive forcing, draft rollback, and streaming.
    hashes=[r["token_sha"] for r in rows]
    mismatch=all(hashes) and len(set(hashes))!=1
    draft_mismatch=any(r["draft_reported"] is not None and r["draft_reported"]!=r["draft_requested"] for r in rows)
    exercised=(before["reasoning_tokens"] or 0)>cap and any(r["reasoning_tokens"]==cap for r in rows)
    draft_verified=all(r["draft_reported"]==r["draft_requested"] for r in rows)
    status="FAIL" if failed or mismatch or draft_mismatch else "PASS" if exercised and all(hashes) and draft_verified else "UNCHECKED"
    return {"status":status,"pad":pad,"cap":cap,"uncapped":before,"runs":rows,
            "forced_path_observed":exercised,"token_hash_mismatch":bool(mismatch),"draft_mode_mismatch":draft_mismatch,
            "draft_modes_verified":draft_verified}

def png_halves(width=128,height=128):
    def chunk(kind,data):
        return struct.pack(">I",len(data))+kind+data+struct.pack(">I",zlib.crc32(kind+data)&0xffffffff)
    row=b"\x00"+b"\xff\x00\x00"*(width//2)+b"\x00\x00\xff"*(width-width//2)
    header=struct.pack(">IIBBBBB",width,height,8,2,0,0,0)
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",header)+chunk(b"IDAT",zlib.compress(row*height))+chunk(b"IEND",b"")

def check_vision():
    if not model_capability("vision"):
        return {"status":"FAIL","why":"vision capability absent"}
    url="data:image/png;base64,"+base64.b64encode(png_halves()).decode("ascii")
    rows=[]
    for side,color in (("left","red"),("right","blue")):
        r=client.chat([{"role":"user","content":[{"type":"text","text":f"Look at the {side} half of the image. What color is it? Answer with only the color name."},
                                                {"type":"image_url","image_url":{"url":url}}]}],
                      max_tokens=1024,thinking=False,temperature=0.,seed=1234)
        row=B.stats(r)
        row.update({"expected":color,"answer":r.content[:160],
                    "correct":bool(re.fullmatch(color+r"[.!]?",r.content.strip().lower()))})
        rows.append(row)
    return {"status":"PASS" if all(r["correct"] for r in rows) else "FAIL","runs":rows}

def check_structure(cap=64):
    schema={"type":"object","properties":{"status":{"type":"string","enum":["ok"]},"count":{"type":"integer","enum":[3]}},
            "required":["status","count"],"additionalProperties":False}
    fmt={"type":"json_schema","json_schema":{"name":"regression","strict":True,"schema":schema}}
    r=client.chat([{"role":"user","content":"Return a JSON object with status ok and count 3."}],
                  max_tokens=1024,thinking=True,reasoning_effort="high" if cap else "low",thinking_budget=cap,
                  response_format=fmt,temperature=0.,seed=1234)
    try:
        correct=json.loads(r.content)=={"status":"ok","count":3}
    except ValueError:
        correct=False
    row=B.stats(r)
    within=cap==0 or (row["reasoning_tokens"] is not None and row["reasoning_tokens"]<=cap)
    return {"status":"PASS" if correct and within and r.finish_reason=="stop" else "FAIL","correct":correct,"within_budget":within,
            "answer":r.content[:200],"usage":row}

def check_tool(cap=64):
    tool={"type":"function","function":{"name":"lookup_asset","description":"Look up the synthetic asset ID. No real tool is executed.",
          "strict":True,"parameters":{"type":"object","properties":{"asset_id":{"type":"string","enum":["lab-123"]}},
          "required":["asset_id"],"additionalProperties":False}}}
    messages=[{"role":"user","content":"Use lookup_asset to look up asset lab-123."}]
    rows=[]
    for stream in (False,True):
        r=client.chat(messages,max_tokens=1024,thinking=True,reasoning_effort="high" if cap else "low",thinking_budget=cap,
                      temperature=0.,seed=1234,tools=[tool],tool_choice={"type":"function","function":{"name":"lookup_asset"}},
                      parallel_tool_calls=False,stream=stream)
        ok=False
        try:
            ok=(r.finish_reason=="tool_calls" and len(r.tool_calls)==1 and r.tool_calls[0]["name"]=="lookup_asset"
                and json.loads(r.tool_calls[0]["arguments"])=={"asset_id":"lab-123"})
        except (ValueError,KeyError,TypeError):
            pass
        row=B.stats(r)
        row.update({"correct":ok,"stream":stream,"within_budget":cap==0 or (row["reasoning_tokens"] is not None and row["reasoning_tokens"]<=cap)})
        rows.append(row)
        if not stream and ok:
            # Supply a harmless synthetic tool response, not an actual tool invocation.
            call=r.raw["choices"][0]["message"]["tool_calls"][0]
            history=messages+[{"role":"assistant","content":None,"tool_calls":[call]},
                              {"role":"tool","tool_call_id":call["id"],"content":"Asset lab-123 status: GREEN."},
                              {"role":"user","content":"What is the asset status? Answer with only the status."}]
            follow=client.chat(history,max_tokens=1024,thinking=False,temperature=0.,seed=1234)
            rows.append({"correct":bool(re.fullmatch(r"green[.!]?",follow.content.strip().lower())),
                         "followup":True,"answer":follow.content[:160],"finish":follow.finish_reason})
    return {"status":"PASS" if all(r["correct"] and r.get("within_budget",True) for r in rows) else "FAIL","runs":rows}

def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("check",choices=["budget","vision","structure","tool","all"],default="all",nargs="?")
    a=p.parse_args()
    checks={"budget":lambda:check_budget(),"vision":check_vision,"structure":check_structure,"tool":check_tool}
    result={}
    for name,fn in checks.items():
        if a.check in ("all",name):
            result[name]=fn()
    print(json.dumps(result,indent=2,allow_nan=False))
    return client.PASS if all(v["status"]=="PASS" for v in result.values()) else client.FAIL

if __name__=="__main__":
    client.run(main)
