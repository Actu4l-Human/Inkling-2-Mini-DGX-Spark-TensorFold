#!/usr/bin/env python3
"""Compatibility benchmark. Replaces the missing bench.py dependency with client.py.
URL is optional (API_URL works). --sizes now counts approximate prompt tokens, not words."""
import argparse
import os
import sys
import uuid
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
    p.add_argument("--tokens",type=int,default=8192)
    p.add_argument("--reps",type=int,default=2)
    p.add_argument("--effort",default="0.2",type=B.effort_value)
    p.add_argument("--thinking-budget",type=int,default=1024)
    p.add_argument("--cache-mode",choices=B.CACHE_MODES,default="cold")
    p.add_argument("--json-out")
    a=p.parse_args()
    if a.url:
        url=a.url.rstrip("/")
        client.API_URL=url[:-3] if url.endswith("/v1") else url
    if min(a.tokens,a.reps)<1 or not 0<=a.thinking_budget<a.tokens or max(a.streams)>16:
        p.error("invalid counts")
    result={"schema_version":2,"model":client.model_id(),"cache_mode":a.cache_mode,"decode":{},"prefill":[]}
    if not a.prefill_only:
        for name,prompt in (("prose",B.PROSE),("code",B.CODE)):
            print("=== "+name+" ===",flush=True)
            result["decode"][name]=B.run_matrix(a.streams,[0],a.reps,a.tokens,a.effort,a.thinking_budget,1234,0.,prompt,cache_mode=a.cache_mode)
    if not a.decode_only:
        for size in a.sizes:
            modes=("cold","warm") if a.cache_mode=="both" else (a.cache_mode,)
            batches={mode:[] for mode in modes}
            for rep in range(a.reps):
                seed=20000+size+rep*7919
                cpt=client.calibrate(client.sentence,seed)[0]
                filler=" ".join(client.filler_units(client.sentence,size,seed,cpt))
                nonce=uuid.uuid4().hex if a.cache_mode!="replay" else None
                prompt=(f"Prefill {nonce}: " if nonce else "")+filler+"\n\nSummarize in one short sentence."
                messages=[{"role":"user","content":prompt}]
                prime=None
                for mode in modes:
                    if mode=="warm" and prime is None:
                        prime=client.chat(messages,max_tokens=64,thinking=False,temperature=0.)
                    r=client.chat(messages,max_tokens=1024,thinking=False,temperature=0.)
                    row=B.stats(r)
                    elapsed=row["prefill_s"]
                    count=row["prompt_tokens"]
                    cached=row["cached_tokens"]
                    row["cache_ratio"]=B.cache_ratio(row)
                    row["prefill_tps"]=(count-cached)/elapsed if row["cache_ratio"] is not None and elapsed else None
                    row.update({"seed":seed,"nonce":nonce,"cache_mode":mode,"repetition":rep})
                    if mode=="warm":
                        row["prime_wall_s"]=prime.seconds
                    if mode=="cold":
                        prime=r
                    batches[mode].append(row)
                    print(f"prefill {mode} {count} tok, cached {cached}, {elapsed}s, {row['prefill_tps']} tok/s, finish {r.finish_reason}",flush=True)
            for mode,rows in batches.items():
                result["prefill"].append({"requested_tokens":size,"cache_mode":mode,"runs":rows})
    if a.json_out:
        B.atomic_json(a.json_out,result)
    return client.PASS

if __name__=="__main__":
    client.run(main)
