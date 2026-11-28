#!/usr/bin/env python3
"""Compatibility benchmark. Replaces the missing bench.py dependency with client.py.
URL is optional (API_URL works). --sizes now counts approximate prompt tokens, not words."""
import argparse
import os
import sys
import time
sys.dont_write_bytecode = True
import client
import bench_agents as B

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("url",nargs="?")
    group=p.add_mutually_exclusive_group()
    group.add_argument("--decode-only",action="store_true")
    group.add_argument("--prefill-only",action="store_true")
    p.add_argument("--streams",default="1,2,4,8",type=B.positive_list)
    p.add_argument("--sizes",default="4000,8000,16000,32000,64000,128000",type=B.positive_list)
    p.add_argument("--tokens",type=int,default=4096)
    p.add_argument("--reps",type=int,default=2)
    p.add_argument("--effort",default="0.2",type=B.effort_value)
    p.add_argument("--thinking-budget",type=int,default=0)
    p.add_argument("--json-out")
    a=p.parse_args()
    if a.url:
        url=a.url.rstrip("/")
        client.API_URL=url[:-3] if url.endswith("/v1") else url
    if min(a.tokens,a.reps)<1 or a.thinking_budget<0 or max(a.streams)>16:
        p.error("invalid counts")
    result={"model":client.model_id(),"decode":{},"prefill":[]}
    if not a.prefill_only:
        for name,prompt in (("prose",B.PROSE),("code",B.CODE)):
            print("=== "+name+" ===",flush=True)
            result["decode"][name]=B.run_matrix(a.streams,[0],a.reps,a.tokens,a.effort,a.thinking_budget,1234,0.,prompt)
    if not a.decode_only:
        for size in a.sizes:
            rows=[]
            for rep in range(a.reps):
                seed=20000+size+rep*7919
                cpt=client.calibrate(client.sentence,seed)[0]
                prompt=" ".join(client.filler_units(client.sentence,size,seed,cpt))+"\n\nSummarize in one short sentence."
                r=client.chat([{"role":"user","content":prompt}],max_tokens=256,thinking=False,temperature=0.)
                row=B.stats(r)
                elapsed=row["prefill_s"]
                count=row["prompt_tokens"]
                cached=row["cached_tokens"]
                row["prefill_tps"]=(count-cached)/elapsed if count is not None and cached is not None and elapsed else None
                rows.append(row)
                print(f"prefill {count} tok, cached {cached}, {elapsed}s, {row['prefill_tps']} tok/s, finish {r.finish_reason}",flush=True)
            result["prefill"].append({"requested_tokens":size,"runs":rows})
    if a.json_out:
        B.atomic_json(a.json_out,result)
    return client.PASS

if __name__=="__main__":
    client.run(main)
