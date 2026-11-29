#!/usr/bin/env python3
"""Self-contained multi-agent benchmark using tools/client.py; no pip packages."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import hashlib
import os
from pathlib import Path
import statistics
import time
import sys
import uuid

sys.dont_write_bytecode = True
import client

def effort_value(text):
    try:
        value = float(text)
    except ValueError:
        if text not in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
            raise argparse.ArgumentTypeError("effort: name or decimal in [0, 0.99]")
        return text
    if not 0 <= value <= .99:
        raise argparse.ArgumentTypeError("numeric effort must be in [0, 0.99]")
    return value

def positive_list(text, allow_zero=False):
    try:
        values = [int(n) for n in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from None
    if not values or any(x < (0 if allow_zero else 1) for x in values):
        raise argparse.ArgumentTypeError("invalid count")
    return values

def percentile(values, fraction):
    if not values:
        return None
    a = sorted(values)
    return a[min(len(a)-1, max(0, int((len(a)-1)*fraction + .5)))]

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temp.open("x", encoding="utf-8") as f:
            json.dump(value, f, indent=2, allow_nan=False)
            f.write("\n")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)

def stats(r):
    usage = r.usage or {}
    details = usage.get("completion_tokens_details") or {}
    tf = r.tensorfold or {}
    return {
        "prompt_tokens": r.prompt_tokens,
        "cached_tokens": r.cached_tokens,
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": details.get("reasoning_tokens"),
        "answer_chars": len(r.content.strip()),
        "tool_calls": len(r.tool_calls),
        "finish": r.finish_reason,
        "wall_s": r.seconds,
        "ttft_s": r.first_token_s,
        "prefill_s": r.prefill_seconds,
        "decode_tps_reported": tf.get("tokens_per_second"),
        "drafted": r.speculative.get("drafted"),
        "accepted": r.speculative.get("accepted"),
        "offered_by_depth": r.speculative.get("offered_by_depth"),
        "accepted_by_depth": r.speculative.get("accepted_by_depth"),
        "tokens_per_round": r.speculative.get("tokens_per_round"),
        "gpu_seconds": tf.get("gpu_seconds"),
        "rounds": tf.get("rounds"),
    }

# A "completed answer" requires visible text AND a normal stop. Tool-call
# workloads have a separate protocol test; tool_calls is not a text completion.
def cache_ratio(row):
    p, c = row.get("prompt_tokens"), row.get("cached_tokens")
    if type(p) is int and type(c) is int and p > 0 and 0 <= c <= p:
        return c / p
    return None


def budget_state(row):
    cap, used = row.get("thinking_budget"), row.get("reasoning_tokens")
    if cap is None or cap == 0:
        return "uncapped"
    if type(used) is not int or used < 0:
        return "missing"
    return "violation" if used > cap else "within"


def summarize(rows, wall):
    if not rows or any(type(r.get("completion_tokens")) is not int or r["completion_tokens"] < 0 for r in rows):
        raise client.ApiError("server did not report completion usage; throughput is unverified")
    tokens = sum(r["completion_tokens"] for r in rows)
    thought = [r["reasoning_tokens"] for r in rows]
    drafted = [r["drafted"] for r in rows]
    accepted = [r["accepted"] for r in rows]
    ttfts = [r["ttft_s"] for r in rows if r["ttft_s"] is not None]
    decode = [r["decode_tps_reported"] for r in rows]
    for r in rows:
        r["cache_ratio"] = cache_ratio(r)
        r["budget_state"] = budget_state(r)
        r["completed_answer"] = r["answer_chars"] > 0 and r["finish"] == "stop"
    cache_rows = [r for r in rows if r["cache_ratio"] is not None]
    total_prompt = sum(r["prompt_tokens"] for r in cache_rows)
    total_cached = sum(r["cached_tokens"] for r in cache_rows)
    completed = sum(r["completed_answer"] for r in rows)
    budget_counts = Counter(r["budget_state"] for r in rows)
    return {
        "wall_s": wall, "aggregate_wall_tps": tokens / wall if wall > 0 else None,
        "completion_tokens": tokens,
        "reasoning_tokens": sum(thought) if all(type(v) is int for v in thought) else None,
        "visible_answers": sum(r["answer_chars"] > 0 for r in rows),
        "completed_answers": completed,
        "empty_answers": sum(r["answer_chars"] == 0 for r in rows),
        "truncated_answers": sum(r["finish"] == "length" for r in rows),
        "normal_stops": sum(r["finish"] in ("stop", "tool_calls") for r in rows),
        "finish_reasons": dict(Counter(r["finish"] or "unknown" for r in rows)),
        "budget_compliant": budget_counts["within"],
        "budget_violations": budget_counts["violation"],
        "missing_reasoning_metrics": budget_counts["missing"],
        "uncapped_requests": budget_counts["uncapped"],
        "cache_ratio": total_cached / total_prompt if len(cache_rows) == len(rows) and total_prompt else None,
        "cache_metrics_present": len(cache_rows),
        "ttft_median_s": statistics.median(ttfts) if ttfts else None,
        "ttft_p95_s": percentile(ttfts, .95),
        "completed_answers_per_min": completed * 60 / wall if wall > 0 else None,
        "sum_reported_decode_tps": sum(decode) if all(isinstance(v,(int,float)) for v in decode) else None,
        "drafted": sum(drafted) if all(v is not None for v in drafted) else None,
        "accepted": sum(accepted) if all(v is not None for v in accepted) else None,
        "requests": rows,
    }


PROSE = "Explain the difference between a queue and a stack, with examples."
CODE = "Write a detailed Python implementation of a concurrent task scheduler with error handling, documentation and unit tests."
CACHE_MODES = ("cold", "warm", "both", "replay")


def make_jobs(streams, pad, tokens, effort, budget, seed, temperature=.6,
              prompt=CODE, draft=True, nonce=None, top_k=0):
    cpt = client.calibrate(client.sentence, seed)[0] if pad else 4.0
    jobs = []
    for i in range(streams):
        # The fresh nonce occurs BEFORE filler, so an earlier run cannot reuse
        # the long prefix. Generation seeds remain independent of cache mode.
        prefix = f"Benchmark {seed}, task {i}: "
        if nonce is not None:
            prefix = f"Benchmark run {nonce}, task {i}, seed {seed}: "
        filler = " ".join(client.filler_units(client.sentence, pad, seed*100+i, cpt)) if pad else ""
        jobs.append({
            "request": i, "pad": pad, "seed": seed+i, "effort": effort,
            "thinking_budget": budget, "max_tokens": tokens, "temperature": temperature,
            "draft_requested": draft, "top_k": top_k,
            "prompt": prefix + (filler + "\n\n" if filler else "") + prompt,
        })
    return jobs


def run_jobs(jobs, timeout=1800, prime_tokens=None):
    if not jobs:
        raise ValueError("at least one job is required")
    client.model_id()

    def one(job):
        tokens = job["max_tokens"] if prime_tokens is None else min(prime_tokens, job["max_tokens"])
        r = client.chat([{"role":"user","content":job["prompt"]}], max_tokens=tokens,
                        thinking=True, reasoning_effort=job["effort"],
                        thinking_budget=job["thinking_budget"], temperature=job["temperature"],
                        seed=job["seed"], stream=True, draft=job["draft_requested"],
                        timeout=timeout, top_p=1., top_k=job.get("top_k",0))
        row = stats(r)
        # Do not retain prompts or reasoning text in performance reports.
        row.update({k:v for k,v in job.items() if k != "prompt"})
        row["prompt_sha256"] = hashlib.sha256(job["prompt"].encode()).hexdigest()
        row["max_tokens"] = tokens
        row["draft_reported"] = r.tensorfold.get("drafts")
        row["token_sha"] = r.token_sha
        if "expected" in job:
            row["correct"] = r.content.strip().lower().rstrip(".!") == job["expected"].lower()
        return row

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        rows = list(pool.map(one, jobs))
    return summarize(rows, time.monotonic()-start)


def run_batch(streams, pad, tokens, effort, budget, seed, temperature=.6,
              prompt=CODE, timeout=1800, draft=True):
    # Keep the old deterministic replay API available for local scripts.
    return run_jobs(make_jobs(streams,pad,tokens,effort,budget,seed,temperature,prompt,draft), timeout)


def matrix_cell(count, pad, mode, runs):
    vals = [r["ttft_median_s"] for r in runs if r["ttft_median_s"] is not None]
    cache = [r["cache_ratio"] for r in runs if r["cache_ratio"] is not None]
    return {
        "streams":count, "pad":pad, "cache_mode":mode, "runs":runs,
        "median_wall_tps":statistics.median(r["aggregate_wall_tps"] for r in runs),
        "median_wall_s":statistics.median(r["wall_s"] for r in runs),
        "visible_answers":[r["visible_answers"] for r in runs],
        "normal_stops":[r["normal_stops"] for r in runs],
        "completed_answers":[r["completed_answers"] for r in runs],
        "median_ttft_s":statistics.median(vals) if vals else None,
        "median_cache_ratio":statistics.median(cache) if len(cache)==len(runs) else None,
    }


def run_matrix(streams, pads, reps, tokens, effort, budget, seed, temperature=.6,
               prompt=CODE, draft=True, *, cache_mode="cold", timeout=1800, top_k=0):
    if cache_mode not in CACHE_MODES:
        raise ValueError("invalid cache mode")
    if type(top_k) is not int or not 0 <= top_k <= 200058:
        raise ValueError("invalid top_k")
    if not streams or not pads or min(streams)<1 or min(pads)<0 or reps<1 or tokens<1:
        raise ValueError("invalid matrix dimensions")
    if not 0 <= budget < tokens:
        raise ValueError("thinking budget must be zero or smaller than total tokens")
    result = []
    for pi,pad in enumerate(pads):
        for count in streams:
            modes = ("cold","warm") if cache_mode=="both" else (cache_mode,)
            batches = {mode:[] for mode in modes}
            for rep in range(reps):
                batch_seed = seed+pi*100000+count*1000+rep
                nonce = None if cache_mode=="replay" else uuid.uuid4().hex
                jobs = make_jobs(count,pad,tokens,effort,budget,batch_seed,temperature,prompt,draft,nonce,top_k=top_k)
                prime = None
                for mode in modes:
                    if mode=="warm" and prime is None:
                        # A separate short generation primes the identical
                        # prompt. Its timing is not included in measured TPS.
                        prime = run_jobs(jobs,timeout,prime_tokens=64)
                    row = run_jobs(jobs,timeout)
                    row.update({"repetition":rep,"cache_mode":mode,"batch_seed":batch_seed,"nonce":nonce})
                    if mode=="warm":
                        row["prime"] = {"wall_s":prime["wall_s"],"cache_ratio":prime["cache_ratio"],
                                        "completion_tokens":prime["completion_tokens"]}
                    batches[mode].append(row)
                    # Paired mode reuses the measured cold batch, not an extra
                    # warmup with a different prompt or cache policy.
                    if mode=="cold":
                        prime = row
                    print(f"pad={pad} streams={count} rep={rep+1}/{reps} {mode} | "
                          f"{row['aggregate_wall_tps']:.2f} wall tok/s | "
                          f"cache={row['cache_ratio']} | visible={row['visible_answers']}/{count} "
                          f"complete={row['completed_answers']}/{count} "
                          f"truncated={row['truncated_answers']} violations={row['budget_violations']} "
                          f"missing_budget={row['missing_reasoning_metrics']}",flush=True)
            for mode,runs in batches.items():
                row = matrix_cell(count,pad,mode,runs)
                print(f"pad={pad} streams={count} {mode} | {row['median_wall_tps']:.2f} wall tok/s | "
                      f"TTFT {row['median_ttft_s']} | cache {row['median_cache_ratio']} | "
                      f"answers {row['visible_answers']} | stops {row['normal_stops']} | "
                      f"completed {row['completed_answers']}",flush=True)
                result.append(row)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--streams",default=os.getenv("STREAMS","1,2,4,8"),type=positive_list)
    p.add_argument("--pad",default=os.getenv("PAD","0"),type=lambda x:positive_list(x,True))
    p.add_argument("--reps",default=os.getenv("REPS","2"),type=int)
    p.add_argument("--tokens",default=os.getenv("TOKENS","8192"),type=int)
    p.add_argument("--effort",default=os.getenv("EFFORT","0.2"),type=effort_value)
    p.add_argument("--thinking-budget",default=os.getenv("THINK_BUDGET","1024"),type=int)
    p.add_argument("--seed",default=1234,type=int)
    p.add_argument("--temperature",default=.6,type=float)
    p.add_argument("--top-k",default=0,type=int)
    p.add_argument("--cache-mode",choices=CACHE_MODES,default="cold")
    p.add_argument("--timeout",type=int,default=1800)
    p.add_argument("--no-draft",action="store_true")
    p.add_argument("--workload",choices=["code","prose"],default="code")
    p.add_argument("--json-out")
    a=p.parse_args()
    if min(a.reps,a.tokens,a.timeout)<1 or not 0<=a.thinking_budget<a.tokens or max(a.streams)>16:
        p.error("positive reps/tokens/timeout, 1..16 streams, and 0 <= thinking budget < tokens required")
    if not 0 <= a.top_k <= 200058:
        p.error("top-k must be between 0 and 200058")
    model=client.model_id()
    config={"model":model,"streams":a.streams,"pads":a.pad,"reps":a.reps,"tokens":a.tokens,
            "effort":a.effort,"thinking_budget":a.thinking_budget,"seed":a.seed,"draft":not a.no_draft,
            "cache_mode":a.cache_mode,"temperature":a.temperature,"top_k":a.top_k,"timeout":a.timeout,"workload":a.workload}
    import validation_identity as I
    config["profile_label"] = os.getenv("PERF_PROFILE", "unspecified")
    config["deployment"] = I.identity(client.API_URL, model, os.getenv("CONTAINER_NAME","inkling2-mini-perf"))
    print(json.dumps(config),flush=True)
    data=run_matrix(a.streams,a.pad,a.reps,a.tokens,a.effort,a.thinking_budget,a.seed,
                    a.temperature,CODE if a.workload=="code" else PROSE,not a.no_draft,
                    cache_mode=a.cache_mode,timeout=a.timeout,top_k=a.top_k)
    if a.json_out:
        atomic_json(a.json_out,{"schema_version":2,"config":config,"matrix":data})
    return client.PASS

if __name__=="__main__":
    client.run(main)
