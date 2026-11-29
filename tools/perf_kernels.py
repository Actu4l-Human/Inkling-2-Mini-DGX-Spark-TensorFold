#!/usr/bin/env python3
"""Aggregate TensorFold [kprof] windows; identify decode kernel candidates from diagnostic runs."""
import argparse
from collections import defaultdict
import json
import re
from pathlib import Path
import bench_agents as B

HEADER=re.compile(r"\[kprof\]\s+(\d+) launches,\s+([0-9.]+) ms in kernels")
ROW=re.compile(r"\[kprof\]\s+([0-9.]+) ms\s+([0-9.]+)%\s+(\d+) calls\s+([0-9.]+) us/call\s+(.+)$")

def analyze(log,skip=1):
    phases=sorted(set(re.findall(r"inkperf kprof phase=(\w+)",log)))
    phase=phases[0] if len(phases)==1 else "mixed" if phases else "unlabeled"
    windows=[]
    for line in log.splitlines():
        header=HEADER.search(line)
        if header:
            windows.append({"cumulative_launches":int(header[1]),"reported_ms":float(header[2]),"rows":[]})
            continue
        row=ROW.search(line)
        if row and windows:
            windows[-1]["rows"].append({"name":row[5].strip(),"ms":float(row[1]),"calls":int(row[3])})
    # Reports reset their per-kernel counters after each window. Do not sum
    # cumulative launch counts. Discard inconsistent/truncated windows.
    complete=[]
    for w in windows:
        total=sum(x["ms"] for x in w["rows"])
        if w["rows"] and abs(total-w["reported_ms"])<=max(.5,.02*w["reported_ms"]):
            complete.append(w)
    selected=complete[skip:]
    totals=defaultdict(lambda:[0.,0])
    for w in selected:
        for x in w["rows"]:
            totals[x["name"]][0]+=x["ms"];totals[x["name"]][1]+=x["calls"]
    total=sum(x[0] for x in totals.values())
    ranked=[{"kernel":name,"ms":ms,"calls":calls,"share":ms/total if total else None,
             "us_per_call":ms*1000/calls if calls else None}
            for name,(ms,calls) in sorted(totals.items(),key=lambda x:-x[1][0])]
    return {"phase":phase,"windows_seen":len(windows),"complete_windows":len(complete),"windows_used":len(selected),
            "total_recorded_kernel_ms":total,"kernels":ranked,
            "note":"Event-instrumented uncaptured launches; prefill, decode and draft work may coexist. Kernel time shares are not end-to-end TPS or predicted speedups."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("log");p.add_argument("--skip-windows",default=1,type=int)
    p.add_argument("--expect-phase",choices=["all","prefill","verify","draft_hold","draft_absorb","draft_read","rollback","other"])
    p.add_argument("--json-out");a=p.parse_args()
    if a.skip_windows<0:p.error("nonnegative skip count required")
    result=analyze(Path(a.log).read_text(errors="replace"),a.skip_windows)
    if a.expect_phase and result["phase"]!=a.expect_phase:
        p.error(f"expected {a.expect_phase} profiler phase, got {result['phase']}")
    print(json.dumps({**result,"kernels":result["kernels"][:20]},indent=2))
    if a.json_out:B.atomic_json(a.json_out,result)
    return 0 if result["windows_used"] else 3
if __name__=="__main__":raise SystemExit(main())
