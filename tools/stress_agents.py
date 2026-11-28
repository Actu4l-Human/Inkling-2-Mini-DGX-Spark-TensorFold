#!/usr/bin/env python3
"""Concurrent mixed-context, mixed-budget stress test. No generated code or tools are executed."""
import argparse
import json
import sys
import uuid

sys.dont_write_bytecode = True
import client
import bench_agents as B

CODE = "Write a Python thread-safe task queue with error handling and three unit tests."
DEFAULT_PADS = (0,3000,12000,24000)
DEFAULT_BUDGETS = (128,512,1024,2048)
DEFAULT_EFFORTS = ("high",.2,.4,.6)


def make_jobs(streams, pads, budgets, efforts, tokens, seed, repetition):
    nonce = uuid.uuid4().hex
    jobs = []
    for lane in range(streams):
        pad = pads[lane % len(pads)]
        budget = budgets[(lane+repetition) % len(budgets)]
        effort = efforts[(lane+repetition) % len(efforts)]
        task_seed = seed+repetition*1000+lane
        prefix = f"Independent stress case {nonce}/{lane}. "
        # The first two lanes use the validated coding prompt (the first
        # default lane requests high effort); the other lanes have
        # objective answers that detect cross-request contamination.
        if lane < 2:
            task = CODE
            expected = None
            if pad:
                cpt = client.calibrate(client.sentence,task_seed)[0]
                filler = " ".join(client.filler_units(client.sentence,pad,task_seed,cpt))
                task = filler+"\n\n"+task
        else:
            # Unique, exact answer per lane. Insert it near 60% depth of
            # long prompts, without embedding the answer in the question.
            expected = f"lab-{task_seed}-{lane}"
            if pad:
                cpt = client.calibrate(client.sentence,task_seed)[0]
                filler = client.filler_units(client.sentence,pad,task_seed,cpt)
                filler.insert(int(.6*len(filler)),f"The unique asset verification code is {expected}.")
                task = " ".join(filler)+"\n\nWhat is the unique asset verification code? Return only the code."
            else:
                task = f"The unique asset verification code is {expected}. Return only that code."
        job = {"request":lane,"pad":pad,"seed":task_seed,"effort":effort,
               "thinking_budget":budget,"max_tokens":tokens,"temperature":0.,
               "draft_requested":True,"prompt":prefix+task,"nonce":nonce,"task_kind":"code" if expected is None else "retrieval"}
        if expected is not None:
            job["expected"] = expected
        jobs.append(job)
    return jobs


def run(streams=8,pads=DEFAULT_PADS,budgets=DEFAULT_BUDGETS,efforts=DEFAULT_EFFORTS,
        reps=2,tokens=8192,seed=37001,timeout=1800):
    if streams < 3 or streams > 16 or reps < 1 or tokens < 2 or timeout < 1:
        raise ValueError("mixed test needs 3..16 streams, positive reps/timeout and output tokens")
    if not pads or min(pads)<0 or len(set(pads))<2 or len(pads)>streams:
        raise ValueError("mixed test requires distinct context sizes fitting in one batch")
    if not budgets or not 0<min(budgets)<=max(budgets)<tokens or len(set(budgets))<2 or len(budgets)>streams:
        raise ValueError("mixed test requires distinct positive budgets smaller than max tokens")
    if not efforts:
        raise ValueError("at least one reasoning effort is required")
    batches = []
    for rep in range(reps):
        jobs = make_jobs(streams,pads,budgets,efforts,tokens,seed,rep)
        batch = B.run_jobs(jobs,timeout)
        batch["repetition"] = rep
        batch["cache_mode"] = "cold"
        batches.append(batch)
        print(f"mixed rep={rep+1}/{reps} | {batch['aggregate_wall_tps']:.2f} wall tok/s | "
              f"completed={batch['completed_answers']}/{streams} "
              f"violations={batch['budget_violations']} missing={batch['missing_reasoning_metrics']}",flush=True)
    rows = [r for batch in batches for r in batch["requests"]]
    scored = [r for r in rows if "expected" in r]
    return {"streams":streams,"pads":list(pads),"budgets":list(budgets),"efforts":list(efforts),
            "reps":reps,"tokens":tokens,"seed":seed,"timeout":timeout,"runs":batches,
            "objective_correct":sum(r.get("correct") is True for r in scored),
            "objective_total":len(scored),
            "cap_reached":sum(r["reasoning_tokens"]==r["thinking_budget"] for r in rows),
            "requested_draft":True}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--streams",type=int,default=8)
    p.add_argument("--pads",type=lambda s:B.positive_list(s,True),default="0,3000,12000,24000")
    p.add_argument("--budgets",type=B.positive_list,default="128,512,1024,2048")
    p.add_argument("--efforts",default="high,0.2,0.4,0.6")
    p.add_argument("--reps",type=int,default=2)
    p.add_argument("--tokens",type=int,default=8192)
    p.add_argument("--seed",type=int,default=37001)
    p.add_argument("--timeout",type=int,default=1800)
    p.add_argument("--json-out")
    a=p.parse_args()
    try:
        result=run(a.streams,a.pads,a.budgets,[B.effort_value(x) for x in a.efforts.split(",")],
                   a.reps,a.tokens,a.seed,a.timeout)
    except ValueError as exc:
        p.error(str(exc))
    # Standalone strict gate; validate.py offers the configurable criteria.
    rows=[r for b in result["runs"] for r in b["requests"]]
    ok=all(r["completed_answer"] and r["budget_state"]=="within" for r in rows)
    ok=ok and result["objective_correct"]==result["objective_total"] and result["objective_total"]>0
    result["status"]="FAIL" if not ok else ("PASS" if result["cap_reached"] else "UNCHECKED")
    if a.json_out:
        B.atomic_json(a.json_out,result)
    print(json.dumps({k:v for k,v in result.items() if k!="runs"},indent=2),flush=True)
    return client.PASS if result["status"]=="PASS" else (client.FAIL if result["status"]=="FAIL" else client.UNCHECKED)


if __name__=="__main__":
    client.run(main)
