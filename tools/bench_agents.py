#!/usr/bin/env python3
"""Self-contained multi-agent benchmark using tools/client.py; no pip packages."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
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
    }

def summarize(rows, wall):
    if any(r["completion_tokens"] is None for r in rows):
        raise client.ApiError("server did not report completion usage; throughput is unverified")
    tokens = sum(r["completion_tokens"] for r in rows)
    thought = [r["reasoning_tokens"] for r in rows]
    drafted = [r["drafted"] for r in rows]
    accepted = [r["accepted"] for r in rows]
    ttfts = [r["ttft_s"] for r in rows if r["ttft_s"] is not None]
    decode = [r["decode_tps_reported"] for r in rows]
    return {
        "wall_s": wall, "aggregate_wall_tps": tokens / wall if wall else None,
        "completion_tokens": tokens,
        "reasoning_tokens": sum(thought) if all(v is not None for v in thought) else None,
        "visible_answers": sum(r["answer_chars"] > 0 for r in rows),
        "normal_stops": sum(r["finish"] in ("stop", "tool_calls") for r in rows),
        "finish_reasons": dict(Counter(r["finish"] or "unknown" for r in rows)),
        "ttft_median_s": statistics.median(ttfts) if ttfts else None,
        "ttft_p95_s": percentile(ttfts, .95),
        "sum_reported_decode_tps": sum(decode) if all(isinstance(v,(int,float)) for v in decode) else None,
        "drafted": sum(drafted) if all(v is not None for v in drafted) else None,
        "accepted": sum(accepted) if all(v is not None for v in accepted) else None,
        "requests": rows,
    }

PROSE = "Explain the difference between a queue and a stack, with examples."
CODE = "Write a detailed Python implementation of a concurrent task scheduler with error handling, documentation and unit tests."

def run_batch(streams, pad, tokens, effort, budget, seed, temperature=.6, prompt=CODE, timeout=1800, draft=True):
    client.model_id()
    cpt = client.calibrate(client.sentence, seed)[0] if pad else 4.0
    # A changing prefix makes each benchmark repetition cold except for the normal shared template prefix.
    prompts = []
    for i in range(streams):
        prefix = f"Benchmark {seed}, task {i}: "
        filler = " ".join(client.filler_units(client.sentence, pad, seed*100+i, cpt)) if pad else ""
        prompts.append(prefix + (filler + "\n\n" if filler else "") + prompt)

    def one(item):
        i, text = item
        r = client.chat([{"role":"user","content":text}], max_tokens=tokens,
                        thinking=True, reasoning_effort=effort, thinking_budget=budget,
                        temperature=temperature, seed=seed+i, stream=True, draft=draft,
                        timeout=timeout, top_p=1., top_k=0)
        return stats(r)

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=streams) as pool:
        rows = list(pool.map(one, enumerate(prompts)))
    return summarize(rows, time.monotonic()-start)

def run_matrix(streams, pads, reps, tokens, effort, budget, seed, temperature=.6, prompt=CODE, draft=True):
    result = []
    for pi,pad in enumerate(pads):
        for count in streams:
            runs = []
            for rep in range(reps):
                runs.append(run_batch(count,pad,tokens,effort,budget,
                                      seed+pi*100000+count*1000+rep,temperature,prompt,draft=draft))
            row = {
                "streams":count, "pad":pad, "runs":runs,
                "median_wall_tps":statistics.median(r["aggregate_wall_tps"] for r in runs),
                "median_wall_s":statistics.median(r["wall_s"] for r in runs),
                "visible_answers":[r["visible_answers"] for r in runs],
                "normal_stops":[r["normal_stops"] for r in runs],
            }
            vals=[r["ttft_median_s"] for r in runs if r["ttft_median_s"] is not None]
            row["median_ttft_s"]=statistics.median(vals) if vals else None
            print(f"pad={pad} streams={count} | {row['median_wall_tps']:.2f} wall tok/s | "
                  f"TTFT {row['median_ttft_s'] if row['median_ttft_s'] is not None else 'n/a'} | "
                  f"answers {row['visible_answers']} | stops {row['normal_stops']}",flush=True)
            result.append(row)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--streams",default=os.getenv("STREAMS","1,2,4,8"),type=positive_list)
    p.add_argument("--pad",default=os.getenv("PAD","0"),type=lambda x:positive_list(x,True))
    p.add_argument("--reps",default=int(os.getenv("REPS","2")),type=int)
    p.add_argument("--tokens",default=int(os.getenv("TOKENS","4096")),type=int)
    p.add_argument("--effort",default=os.getenv("EFFORT","0.2"),type=effort_value)
    p.add_argument("--thinking-budget",default=int(os.getenv("THINK_BUDGET","0")),type=int)
    p.add_argument("--seed",default=1234,type=int)
    p.add_argument("--temperature",default=.6,type=float)
    p.add_argument("--no-draft",action="store_true")
    p.add_argument("--workload",choices=["code","prose"],default="code")
    p.add_argument("--json-out")
    a=p.parse_args()
    if min(a.reps,a.tokens)<1 or a.thinking_budget<0 or max(a.streams)>16:
        p.error("positive reps/tokens, 1..16 streams, nonnegative thinking budget required")
    model=client.model_id()
    config={"model":model,"streams":a.streams,"pads":a.pad,"reps":a.reps,"tokens":a.tokens,
            "effort":a.effort,"thinking_budget":a.thinking_budget,"seed":a.seed,"draft":not a.no_draft}
    print(json.dumps(config),flush=True)
    data=run_matrix(a.streams,a.pad,a.reps,a.tokens,a.effort,a.thinking_budget,a.seed,
                    a.temperature,CODE if a.workload=="code" else PROSE,not a.no_draft)
    if a.json_out:
        atomic_json(a.json_out,{"config":config,"matrix":data})
    return client.PASS

if __name__=="__main__":
    client.run(main)
