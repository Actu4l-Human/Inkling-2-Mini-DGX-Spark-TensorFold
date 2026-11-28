#!/usr/bin/env python3
"""Measure reasoning, visible-answer correctness, latency and draft acceptance across seeds."""
import argparse
import json
import re
import sys
sys.dont_write_bytecode=True
import client
import bench_agents as B

# Objective small tasks, not a substitute for a general coding benchmark.
TASKS=[
    ("arithmetic","Compute (17 * 23) + 41. Reply with only the integer.","432"),
    ("sequence","What is the next number in 2, 6, 12, 20, 30? Reply with only the integer.","42"),
    ("logic","All marbles are red. This object is a marble. Is it red? Reply yes or no only.","yes"),
]

def run(efforts=(.1,.2,.4,.54,.6,.9),seeds=(1234,4321,2026),budget=0,tokens=4096):
    rows=[]
    for effort in efforts:
        for seed in seeds:
            for name,prompt,expected in TASKS:
                r=client.chat([{"role":"user","content":prompt}],max_tokens=tokens,thinking=True,
                              reasoning_effort=effort,thinking_budget=budget,temperature=.6,seed=seed)
                row=B.stats(r)
                row.update({"task":name,"effort":effort,"seed":seed,"expected":expected,"answer":r.content[:160],
                            "correct":bool(re.fullmatch(re.escape(expected)+r"[.!]?",r.content.strip().lower()))})
                rows.append(row)
                print(f"effort={effort} seed={seed} {name}: reasoning={row['reasoning_tokens']} "
                      f"total={row['completion_tokens']} wall={row['wall_s']:.2f}s correct={row['correct']}",flush=True)
    return {"status":"PASS" if all(r["correct"] for r in rows) else "FAIL",
            "correct":sum(r["correct"] for r in rows),"total":len(rows),"runs":rows}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--efforts",default=".1,.2,.4,.54,.6,.9")
    p.add_argument("--seeds",default="1234,4321,2026",type=B.positive_list)
    p.add_argument("--thinking-budget",type=int,default=0)
    p.add_argument("--tokens",type=int,default=4096)
    p.add_argument("--json-out")
    a=p.parse_args()
    result=run(tuple(B.effort_value(x) for x in a.efforts.split(",")),a.seeds,a.thinking_budget,a.tokens)
    if a.json_out:
        B.atomic_json(a.json_out,result)
    print(f"Correct: {result['correct']}/{result['total']}")
    return client.PASS if result["status"]=="PASS" else client.FAIL

if __name__=="__main__":
    client.run(main)
