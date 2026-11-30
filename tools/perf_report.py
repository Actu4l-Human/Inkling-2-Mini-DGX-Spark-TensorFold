#!/usr/bin/env python3
"""Compare per-request and per-depth benchmark telemetry without confusing wall and decode TPS."""
import argparse
import json
import math
import statistics
from pathlib import Path
import bench_agents as B

WORKLOAD_KEYS=("model","streams","pads","reps","tokens","effort","thinking_budget","seed",
               "draft","cache_mode","temperature","top_k","workload")

def numeric(v):
    return type(v) in (int,float) and math.isfinite(v)

def median(values):
    vals=[v for v in values if numeric(v)]
    return statistics.median(vals) if vals else None

def depth_metrics(rows):
    offered=[]; accepted=[]; valid=0
    for r in rows:
        o,a=r.get("offered_by_depth"),r.get("accepted_by_depth")
        if not isinstance(o,list) or not isinstance(a,list) or len(o)!=len(a) or not o:
            continue
        if any(type(x) is not int or type(y) is not int or not 0<=y<=x for x,y in zip(o,a)):
            continue
        if sum(o)!=r.get("drafted") or sum(a)!=r.get("accepted"):
            continue
        valid+=1
        while len(offered)<len(o):
            offered.append(0);accepted.append(0)
        for i,(x,y) in enumerate(zip(o,a)):
            offered[i]+=x;accepted[i]+=y
    return {"requests_with_valid_depth_metrics":valid,
            "depths":[{"depth":i+1,"offered":x,"accepted":y,"acceptance":y/x if x else None}
                      for i,(x,y) in enumerate(zip(offered,accepted))]}

def committed_efficiency(rows):
    valid=[r for r in rows if type(r.get("completion_tokens")) is int and r["completion_tokens"]>=0
           and type(r.get("rounds")) is int and r["rounds"]>0
           and type(r.get("drafted")) is int and type(r.get("accepted")) is int
           and 0<=r["accepted"]<=r["drafted"]]
    tokens=sum(r["completion_tokens"] for r in valid)
    rounds=sum(r["rounds"] for r in valid)
    drafts=sum(r["drafted"] for r in valid)
    accepted=sum(r["accepted"] for r in valid)
    gpu=[r for r in valid if numeric(r.get("gpu_seconds")) and r["gpu_seconds"]>0]
    gpu_seconds=sum(r["gpu_seconds"] for r in gpu)
    gpu_tokens=sum(r["completion_tokens"] for r in gpu)
    return {"efficiency_requests":len(valid), "committed_tokens_per_reported_round":tokens/rounds if rounds else None,
            "proposed_per_committed_token":drafts/tokens if tokens else None,
            "rejected_per_committed_token":(drafts-accepted)/tokens if tokens else None,
            "accepted_per_reported_round":accepted/rounds if rounds else None,
            "gpu_seconds_per_reported_token":gpu_seconds/gpu_tokens if gpu_tokens else None,
            "gpu_efficiency_requests":len(gpu)}

def extract(report):
    node=report.get("checks",{}).get("agent_throughput",report)
    config=node.get("config",report.get("config",{}))
    cells={}
    for cell in node["matrix"]:
        key=(cell["pad"],cell["streams"],cell.get("cache_mode",config.get("cache_mode","unknown")))
        if key in cells: raise ValueError("duplicate benchmark cell")
        rows=[r for run in cell["runs"] for r in run["requests"]]
        rates=[r["decode_tps_reported"] for r in rows if numeric(r.get("decode_tps_reported"))]
        draft=sum(r.get("drafted") or 0 for r in rows); keep=sum(r.get("accepted") or 0 for r in rows)
        complete=sum(r.get("answer_chars",0)>0 and r.get("finish")=="stop" for r in rows)
        budget_ok=sum(B.budget_state(r)=="within" for r in rows)
        walls=[r["aggregate_wall_tps"] for r in cell["runs"] if numeric(r.get("aggregate_wall_tps"))]
        ttfts=[r["ttft_s"] for r in rows if numeric(r.get("ttft_s"))]
        prompt_lengths=[r["prompt_tokens"] for r in rows if numeric(r.get("prompt_tokens"))]
        cells[key]={"pad":key[0],"streams":key[1],"cache_mode":key[2],
                    "requests":len(rows),"completed":complete,"budget_ok":budget_ok,
                    "aggregate_wall_tps":cell.get("median_wall_tps"),"decode_median":median(rates),
                    "decode_p10":B.percentile(rates,.1),"decode_min":min(rates) if rates else None,
                    "decode_max":max(rates) if rates else None,"decode_coverage":len(rates),
                    "acceptance":keep/draft if draft else None,"drafted":draft,"accepted":keep,
                    "tokens_per_round_median":median(r.get("tokens_per_round") for r in rows),
                    "completion_tokens_median":median(r.get("completion_tokens") for r in rows),
                    "reasoning_tokens_median":median(r.get("reasoning_tokens") for r in rows),
                    "answer_chars_median":median(r.get("answer_chars") for r in rows),
                    "request_wall_median_s":median(r.get("wall_s") for r in rows),
                    "batch_wall_median_s":median(r.get("wall_s") for r in cell["runs"]),
                    "answers_per_min_median":median(r.get("completed_answers_per_min") for r in cell["runs"]),
                    "wall_tps_repetitions":walls,
                    "wall_tps_min":min(walls) if walls else None,
                    "wall_tps_max":max(walls) if walls else None,
                    "prompt_tokens_max":max(prompt_lengths) if prompt_lengths else None,
                    "prefill_median_s":median(r.get("prefill_s") for r in rows),
                    "ttft_median_s":cell.get("median_ttft_s"),"ttft_p95_s":B.percentile(ttfts,.95),
                    "cache_ratio":cell.get("median_cache_ratio"),
                    **depth_metrics(rows),**committed_efficiency(rows),"rows":rows}
    return config,cells

def changed(old,new):
    return 100*(new/old-1) if numeric(old) and numeric(new) and old>0 else None

def paired_rows(a,b):
    def key(r):return (r.get("seed"),r.get("request"),r.get("pad"))
    left={key(r):r for r in a};right={key(r):r for r in b}
    if len(left)!=len(a) or len(right)!=len(b) or set(left)!=set(right):
        return False,False,None
    same_hash=all(r.get("prompt_sha256") and r.get("prompt_sha256")==right[k].get("prompt_sha256") for k,r in left.items())
    same_length=all(r.get("prompt_tokens")==right[k].get("prompt_tokens") for k,r in left.items())
    token_match=all(r.get("token_sha") and r.get("token_sha")==right[k].get("token_sha") for k,r in left.items())
    return bool(same_hash),bool(same_length),bool(token_match)

def compare(before,after,cache_tolerance=.05):
    ac,aa=extract(before);bc,bb=extract(after)
    diffs=[k for k in WORKLOAD_KEYS if ac.get(k,0 if k=="top_k" else None)!=bc.get(k,0 if k=="top_k" else None)]
    comparisons=[]
    for key,b in bb.items():
        a=aa.get(key)
        if not a:continue
        exact_prompt,same_length,token_match=paired_rows(a["rows"],b["rows"])
        cache_ok=numeric(a["cache_ratio"]) and numeric(b["cache_ratio"]) and abs(a["cache_ratio"]-b["cache_ratio"])<=cache_tolerance
        complete=b["requests"]>0 and b["completed"]==b["requests"] and b["budget_ok"]==b["requests"]
        baseline_complete=a["requests"]>0 and a["completed"]==a["requests"] and a["budget_ok"]==a["requests"]
        comparable=not diffs and exact_prompt and same_length and cache_ok and a["requests"]==b["requests"] and a["decode_coverage"]==a["requests"] and b["decode_coverage"]==b["requests"]
        comparisons.append({"pad":key[0],"streams":key[1],"cache_mode":key[2],"comparable":comparable,
                            "prompt_hashes_match":exact_prompt,"prompt_lengths_match":same_length,
                            "output_token_hashes_match":token_match,"cache_within_tolerance":cache_ok,
                            "all_completed_and_budget_compliant":complete,
                            "both_completed_and_budget_compliant":baseline_complete and complete,
                            "decode_median_pct":changed(a["decode_median"],b["decode_median"]),
                            "decode_p10_pct":changed(a["decode_p10"],b["decode_p10"]),
                            "decode_min_pct":changed(a["decode_min"],b["decode_min"]),
                            "aggregate_wall_pct":changed(a["aggregate_wall_tps"],b["aggregate_wall_tps"]),
                            "answers_per_min_pct":changed(a["answers_per_min_median"],b["answers_per_min_median"]),
                            "completion_tokens_median_pct":changed(a["completion_tokens_median"],b["completion_tokens_median"]),
                            "reasoning_tokens_median_pct":changed(a["reasoning_tokens_median"],b["reasoning_tokens_median"]),
                            "ttft_p95_pct":changed(a["ttft_p95_s"],b["ttft_p95_s"]),
                            "committed_per_round_pct":changed(a["committed_tokens_per_reported_round"],b["committed_tokens_per_reported_round"]),
                            "rejected_per_token_pct":changed(a["rejected_per_committed_token"],b["rejected_per_committed_token"]),
                            "batch_wall_pct":changed(a["batch_wall_median_s"],b["batch_wall_median_s"])})
    return {"workload_differences":diffs,"missing_cells":[list(x) for x in aa.keys()-bb.keys()],
            "new_cells":[list(x) for x in bb.keys()-aa.keys()],"comparisons":comparisons,
            "note":"Historical reports without prompt hashes are descriptive only, not exact matched comparisons. A performance result is not full qualification."}

def clean(cells):
    return [{k:v for k,v in c.items() if k!="rows"} for c in cells.values()]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",nargs="+",help="one report to summarize, two to compare")
    p.add_argument("--cache-tolerance",type=float,default=.05)
    p.add_argument("--json-out")
    a=p.parse_args()
    if len(a.report)>2 or not 0<=a.cache_tolerance<=1:p.error("one or two reports, cache tolerance in [0,1]")
    reports=[json.loads(Path(x).read_text()) for x in a.report]
    output={"reports":[{"path":path,"config":extract(r)[0],"cells":clean(extract(r)[1])}
                       for path,r in zip(a.report,reports)]}
    if len(reports)==2:output["comparison"]=compare(*reports,a.cache_tolerance)
    for entry in output["reports"]:
        print("\n"+entry["path"])
        print("pad      lanes mode     wall TPS  decode median  p10      min      accept%  complete   cap")
        for c in entry["cells"]:
            def fmt(v):return f"{v:8.2f}" if numeric(v) else "     n/a"
            print(f"{c['pad']:8} {c['streams']:5} {c['cache_mode']:8} {fmt(c['aggregate_wall_tps'])} "
                  f"{fmt(c['decode_median'])} {fmt(c['decode_p10'])} {fmt(c['decode_min'])} "
                  f"{fmt(100*c['acceptance'] if c['acceptance'] is not None else None)} "
                  f"{c['completed']}/{c['requests']} {c['budget_ok']}/{c['requests']}")
    if "comparison" in output:print(json.dumps(output["comparison"],indent=2))
    if a.json_out:B.atomic_json(a.json_out,output)
    return 0

if __name__=="__main__":raise SystemExit(main())
