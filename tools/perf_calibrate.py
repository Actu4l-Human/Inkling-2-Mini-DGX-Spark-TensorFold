#!/usr/bin/env python3
"""Fit measured verify/child-hold medians from diagnostic logs; never auto-apply to a live engine."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
import bench_agents as B

VERIFY=re.compile(r"verify rows=(\d+) streams=(\d+) wide=\w+ ms=([0-9.]+)")
HOLD=re.compile(r"inkperf hold drafter=(dflash2|dspark) streams=(\d+) depth=(\d+) min_pos=(\d+) max_pos=(\d+) ms=([0-9.]+)")
POLICY=re.compile(r"inkperf context_policy streams=(\d+) min_pos=(\d+) max_pos=(\d+) sampled=(true|false) min_rows=(\d+) max_rows=(\d+) first=(\d+) last=(\d+) covered=(true|false) selected=(true|false) strict=(true|false)")
GRAPH=re.compile(r"inkperf graph calls=(\d+) hits=(\d+) misses=(\d+) evictions=(\d+)")
CONTEXT=re.compile(r"inkperf verify streams=(\d+) rows=(\d+) min_pos=(\d+) max_pos=(\d+) sum_pos=(\d+) sampled=(true|false) ms=([0-9.]+)")
BOUNDS=(4096,8192,16384,32768,65536,131072,262144,524288,1048576,2097152)

def bucket(pos):
    return next((b for b in BOUNDS if pos<=b),None)

def parse(text,min_samples=8,discard=2,verify_streams=None,max_pos=None):
    verify=defaultdict(list);hold=defaultdict(list);hold_context=defaultdict(list);context=defaultdict(list);graph=[];policy=defaultdict(lambda: {"calls":0,"selected":0,"covered":0,"selected_outside_anchors":0})
    for line in text.splitlines():
        m=VERIFY.search(line)
        if m:
            rows,streams=map(int,m.groups()[:2]);ms=float(m[3])
            if max_pos is None and 1<=streams<=rows<=64 and 0<ms<10000 and (verify_streams is None or streams==verify_streams):
                verify[rows].append(ms)
        m=CONTEXT.search(line)
        if m:
            streams,rows,lo,hi,total=map(int,m.groups()[:5])
            mode=int(m[6]=="true");ms=float(m[7]);upper=bucket(hi)
            if (2<=streams<=16 and streams<=rows<=64 and 0<ms<10000 and
                lo<=hi and lo*streams<=total<=hi*streams and upper is not None and bucket(lo)==upper and
                (verify_streams is None or streams==verify_streams) and (max_pos is None or hi<=max_pos)):
                context[(streams,upper,mode,rows)].append(ms)
        m=HOLD.search(line)
        if m:
            name=m[1];streams,depth,lo,hi=map(int,m.groups()[1:5]);ms=float(m[6])
            if 1<=streams<=16 and 1<=depth<=7 and 0<ms<10000 and lo<=hi and (max_pos is None or hi<=max_pos):
                hold[(name,streams,depth)].append(ms)
                if bucket(hi) is not None and bucket(lo)==bucket(hi):
                    hold_context[(name,streams,depth,bucket(hi))].append(ms)
        m=POLICY.search(line)
        if m:
            streams,lo,hi=map(int,m.groups()[:3])
            upper=bucket(hi)
            if upper is not None and (verify_streams is None or streams==verify_streams) and (max_pos is None or hi<=max_pos):
                key=(streams,upper,m[4]=="true",m[11]=="true",bucket(lo)!=upper)
                row=policy[key]
                covered=m[9]=="true";selected=m[10]=="true"
                row["calls"]+=1
                row["selected"]+=selected
                row["covered"]+=covered
                row["selected_outside_anchors"]+=selected and not covered
        m=GRAPH.search(line)
        if m:
            calls,hits,misses,evictions=map(int,m.groups())
            if hits+misses==calls and evictions<=misses:
                graph.append({"calls":calls,"hits":hits,"misses":misses,"evictions":evictions,
                              "hit_ratio":hits/calls if calls else None})
    def stats(values):
        values=values[discard:]
        return {"samples":len(values),"median_ms":statistics.median(values) if len(values)>=min_samples else None,
                "p95_ms":B.percentile(values,.95) if len(values)>=min_samples else None}
    v=[{"rows":w,**stats(x)} for w,x in sorted(verify.items())]
    h=[{"drafter":name,"streams":s,"depth":d,**stats(x)} for (name,s,d),x in sorted(hold.items())]
    hold_contextual=[{"drafter":name,"streams":s,"depth":d,"upper":u,**stats(x)} for (name,s,d,u),x in sorted(hold_context.items())]
    contextual=[{"streams":s,"upper":u,"sampled":mode,"rows":w,**stats(x)}
                for (s,u,mode,w),x in sorted(context.items())]
    supported=defaultdict(list)
    for x in contextual:
        if x["median_ms"] is not None:
            supported[(x["streams"],x["upper"],x["sampled"])].append(x)
    coverage=[]
    for (streams,upper,sampled),rows in sorted(supported.items()):
        widths=[x["rows"] for x in rows]
        coverage.append({"streams":streams,"upper":upper,"sampled":sampled,
                         "widths":widths,"first":min(widths),"last":max(widths),
                         "base_width_measured":streams in widths,
                         "candidate":len(widths)>=3})
    policy_rows=[{"streams":s,"upper":u,"sampled":mode,"strict":strict,"mixed_bucket":mixed,**v}
                 for (s,u,mode,strict,mixed),v in sorted(policy.items())]
    env={}
    chosen=[x for rows in supported.values() if len(rows)>=3 for x in rows]
    if chosen:
        env["TF_INKLING2_PERF_CONTEXT_MS"]=",".join(
            f"{x['streams']}:{x['upper']}:{x['sampled']}:{x['rows']}:{x['median_ms']:.4f}" for x in chosen)
    selected=[x for x in v if x["median_ms"] is not None]
    if selected:
        env["TF_INKLING2_PERF_VERIFY_MS"]=",".join(f"{x['rows']}:{x['median_ms']:.4f}" for x in selected)
    for name,key in (("dflash2","TF_INKLING2_PERF_DFLASH_HOLD_MS"),("dspark","TF_INKLING2_PERF_DSPARK_HOLD_MS")):
        selected=[x for x in h if x["drafter"]==name and x["median_ms"] is not None]
        # Insufficient observations retain the built-in whole child curve.
        if len({x["streams"] for x in selected})>=2:
            env[key]=",".join(f"{x['streams']}:{x['depth']}:{x['median_ms']:.4f}" for x in selected)
    return {"verify":v,"holds":h,"contextual_holds":hold_contextual,"contextual_verify":contextual,"context_coverage":coverage,"context_policy":policy_rows,"graphs":graph,"env_candidates":env,
            "criteria":{"min_samples":min_samples,"discard_per_bucket":discard,"verify_streams":verify_streams,"max_hold_position":max_pos},
            "caveats":["Synchronized diagnostic timings are not end-to-end benchmark TPS.",
                       "Verification widths aggregate observed contexts; use a dedicated workload per calibration.",
                       "Unmeasured hold points interpolate/extrapolate from the selected curve; review coverage before applying.",
                       "Never reuse a fitted curve across incompatible hardware, model, cache, drafter or kernel profiles without retesting."]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("log")
    p.add_argument("--min-samples",type=int,default=8)
    p.add_argument("--discard",type=int,default=2)
    p.add_argument("--verify-streams",type=int)
    p.add_argument("--max-pos",type=int)
    p.add_argument("--json-out",required=True)
    p.add_argument("--env-out",help="write reviewable candidate assignments, do not source automatically")
    p.add_argument("--context-only",action="store_true",help="emit only context-specific curve candidates")
    a=p.parse_args()
    if a.min_samples<1 or a.discard<0 or (a.verify_streams is not None and not 1<=a.verify_streams<=16) or (a.max_pos is not None and a.max_pos<1):p.error("invalid coverage settings")
    raw=Path(a.log).read_bytes()
    result=parse(raw.decode(errors="replace"),a.min_samples,a.discard,a.verify_streams,a.max_pos)
    result["source_sha256"]=hashlib.sha256(raw).hexdigest()
    if a.context_only:
        result["env_candidates"]={k:v for k,v in result["env_candidates"].items() if k=="TF_INKLING2_PERF_CONTEXT_MS"}
    B.atomic_json(a.json_out,result)
    if a.env_out:
        target=Path(a.env_out)
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open("x") as out:
            out.write("# Review before applying. Diagnostic medians, not qualified defaults.\n")
            for key,value in result["env_candidates"].items():out.write(key+"="+value+"\n")
    print(json.dumps(result["env_candidates"],indent=2))
    return 0 if result["env_candidates"] else 3

if __name__=="__main__":raise SystemExit(main())
