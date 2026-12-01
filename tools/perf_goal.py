#!/usr/bin/env python3
"""Judge the fixed 8x12K benchmark. A performance pass is NOT quality qualification."""
import argparse
import json
import math
import statistics
from pathlib import Path
import bench_agents as B
import perf_report as R

KEY = (12000, 8, "replay")
WORKLOAD = {"streams":[8],"pads":[12000],"tokens":8192,"effort":0.2,
            "thinking_budget":1024,"cache_mode":"replay","temperature":0.6,
            "top_k":0,"draft":True,"workload":"code"}
DEP_KEYS = ("revision","patch_hash","image_id","tool_hash")

def require(ok, message):
    if not ok:
        raise ValueError(message)

def load(path):
    p = Path(path)
    report = json.loads(p.read_text())
    settings = json.loads(p.with_suffix(".settings.json").read_text())
    cfg, cells = R.extract(report)
    require(all(cfg.get(k)==v for k,v in WORKLOAD.items()), "not the fixed 8x12K workload: "+str(p))
    require(set(cells)=={KEY}, "expected exactly one 8x12K replay cell")
    c = cells[KEY]
    label = cfg.get("profile_label")
    dep = cfg.get("deployment",{})
    require(isinstance(label,str) and label.startswith("p72-"), "not a p72 performance arm")
    require(settings.get("profile")==label and settings.get("container_id")==dep.get("container_id")
            and settings.get("image_id")==dep.get("image_id"), "container/settings identity mismatch")
    require(dep.get("source")=="local-container" and dep.get("instance_id") and
            all(isinstance(dep.get(k),str) and dep[k] not in ("","unverified-local") for k in DEP_KEYS),
            "missing local engine/checkpoint identity")
    require(not settings.get("trace") and settings.get("shared_costs")=="1", "diagnostic or unmatched pricing run")
    geo=settings.get("geometry",{})
    require(geo.get("context")=="262144" and geo.get("parallel")=="8" and geo.get("kv")=="fp8",
            "expected shared FP8 256K/8-lane geometry")
    tune=settings.get("tuning",{})
    require(tune.get("TENSORFOLD_PREFILL_POLICY")=="fcfs" and
            tune.get("TF_INKLING2_SHARED_KV")=="1" and tune.get("TF_INKLING2_PERF_FP8_PAGES")=="1",
            "expected FCFS and shared FP8 pages")
    require(geo.get("prompt_cache_gib")=="20" and geo.get("max_tokens")=="16384",
            "expected original cache and server token limits")
    require(settings.get("memory_reserve_gib")=="12", "expected original memory reserve")
    reps=cfg.get("reps")
    wall=c["wall_tps_repetitions"]
    require(type(reps) is int and reps>0 and len(wall)==reps and all(R.numeric(x) and x>0 for x in wall),
            "missing repetition throughput")
    require(c["requests"]==8*reps and c["completed"]==c["requests"] and
            c["budget_ok"]==c["requests"] and c["decode_coverage"]==c["requests"],
            "completion, budget or decode telemetry gate failed")
    require(all(R.numeric(c.get(k)) and c[k]>0 for k in
                ("ttft_median_s","ttft_p95_s","decode_min","answers_per_min_median","completion_tokens_median")),
            "missing latency, completion or answer-rate metrics")
    return {"path":str(p),"report":report,"config":cfg,"cell":c,"settings":settings,
            "profile":label,"deployment":dep}

def metrics(arms,target):
    walls=[v for x in arms for v in x["cell"]["wall_tps_repetitions"]]
    cs=[x["cell"] for x in arms]
    return {"sessions":len(arms),"repetitions":len(walls),"requests":sum(c["requests"] for c in cs),
            "profile":arms[0]["profile"],"wall_tps":walls,"minimum_wall_tps":min(walls),
            "median_wall_tps":statistics.median(walls),"maximum_wall_tps":max(walls),
            "repetitions_at_target":sum(v>=target for v in walls),
            "mean_session_median_ttft_s":statistics.mean(c["ttft_median_s"] for c in cs),
            "worst_session_p95_ttft_s":max(c["ttft_p95_s"] for c in cs),
            "minimum_stream_decode_tps":min(c["decode_min"] for c in cs),
            "mean_session_median_answers_per_min":statistics.mean(c["answers_per_min_median"] for c in cs),
            "mean_session_median_completion_tokens":statistics.mean(c["completion_tokens_median"] for c in cs),
            "mean_session_median_reasoning_tokens":R.median(c.get("reasoning_tokens_median") for c in cs)}

def setting_key(x):
    s=x["settings"]
    return {k:s.get(k) for k in ("geometry","hardware","tuning","depth_cap","trace","shared_costs",
                                "adaptive","calibration_active","calibration_sha256","memory_reserve_gib")}

def compare_sessions(a,b):
    da,db=a["deployment"],b["deployment"]
    require(all(da[k]==db[k] for k in DEP_KEYS), "engine/checkpoint/tool identity differs")
    sa,sb=a["settings"],b["settings"]
    require(all(sa.get(k)==sb.get(k) for k in ("geometry","hardware","memory_reserve_gib")),
            "hardware/geometry differs")
    require(sa.get("hardware",{}).get("gpu_driver") not in (None,"","unverified"),
            "GPU/driver identity unavailable")
    require(sa["tuning"].get("TENSORFOLD_PREFILL_TOKENS")==sb["tuning"].get("TENSORFOLD_PREFILL_TOKENS"),
            "FCFS chunk setting differs")
    pairs=R.compare(a["report"],b["report"],cache_tolerance=.005)["comparisons"]
    require(len(pairs)==1 and pairs[0]["comparable"] and pairs[0]["both_completed_and_budget_compliant"],
            "workload, prompt hashes/lengths, cache or telemetry differ")
    return pairs[0]

def evaluate(arms,mode,target=200):
    require(R.numeric(target) and target>0,"target must be finite and positive")
    require(bool(arms),"no performance reports")
    require(len({a["deployment"]["instance_id"] for a in arms})==len(arms),"duplicate deployment instance")
    if mode=="screen":
        require(arms[0]["profile"]=="p72-ref","screen requires p72-ref first")
        for arm in arms[1:]:
            compare_sessions(arms[0],arm)
        ranked=sorted((metrics([x],target) for x in arms),key=lambda m:m["median_wall_tps"],reverse=True)
        return {"status":"SCREEN_ONLY","target":target,"ranked":ranked,
                "note":"Single-session results are exploratory. Confirm the winner and run quality checks."}
    require(mode=="confirm" and len(arms)==4,"confirm requires four reports in A-B-B-A order")
    a1,b1,b2,a2=arms
    require(a1["profile"]==a2["profile"]=="p72-ref" and b1["profile"]==b2["profile"]!="p72-ref",
            "expected p72-ref, candidate, candidate, p72-ref")
    require(all(x["config"]["reps"]>=3 for x in arms),"confirm requires >=3 repetitions per session")
    require(setting_key(a1)==setting_key(a2) and setting_key(b1)==setting_key(b2),
            "effective settings changed within an arm")
    paired=[compare_sessions(a1,x) for x in arms[1:]]
    a,b=metrics([a1,a2],target),metrics([b1,b2],target)
    # Every repetition, not just peak or median, must clear the requested floor.
    passed=b["minimum_wall_tps"]>=target
    return {"status":"PERFORMANCE_PASS" if passed else "BELOW_TARGET","target":target,
            "baseline":a,"candidate":b,"median_wall_improvement_pct":100*(b["median_wall_tps"]/a["median_wall_tps"]-1),
            "all_candidate_repetitions_at_target":passed,
            "sampled_token_hashes_match_baseline":all(x["output_token_hashes_match"] for x in paired[:2]),
            "note":"Performance gate only. Compare answer lengths, answer rate, TTFT and tail decode; independently qualify output quality and long-context behavior."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["screen","confirm"])
    p.add_argument("reports",nargs="+")
    p.add_argument("--target",type=float,default=200)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    try:
        result=evaluate([load(x) for x in a.reports],a.mode,a.target)
        result["reports"]=a.reports
        B.atomic_json(a.output,result)
    except (OSError,ValueError,TypeError,KeyError,IndexError) as e:
        p.exit(2,"performance goal: "+str(e)+"\n")
    print(json.dumps(result,indent=2))
    return 3 if result["status"]=="BELOW_TARGET" else 0

if __name__=="__main__":raise SystemExit(main())
