#!/usr/bin/env python3
"""Summarize p71 scale lease timings and keyed BV diagnostics (not a quality gate)."""
import argparse
import json
import re
from pathlib import Path
import bench_agents as B

SCALE = re.compile(r"inkperf scale_pages kind=(acquire|release) slot=(\d+) mapped=(\d+) reserved=(\d+) ms=([0-9.]+)")
BV = re.compile(r"dflash2 bv stats \(keyed\): windows=(\d+) drafts/w=([0-9.]+) kept/w=([0-9.]+) bv_sim_kept/w=([0-9.]+) E_bv/w=([0-9.]+) E_chain/w=([0-9.]+) row_match keyed=([0-9.]+) best=([0-9.]+)")

def summarize(text):
    leases=[]; shadow=[]; rejected=0
    for line in text.splitlines():
        m=SCALE.search(line)
        if m:
            kind=m[1]; slot,mapped,reserved=map(int,m.groups()[1:4]); ms=float(m[5])
            if mapped>reserved or reserved<=0 or ms<0:
                rejected+=1; continue
            leases.append(dict(kind=kind,slot=slot,mapped=mapped,reserved=reserved,ms=ms))
        m=BV.search(line)
        if m:
            windows=int(m[1]); vals=list(map(float,m.groups()[1:]))
            if windows<=0 or vals[0]<0 or vals[1]>vals[0]+.001 or any(not 0<=v<=1 for v in vals[-2:]):
                rejected+=1; continue
            shadow.append(dict(zip(("windows","drafts_per_window","keyed_kept_per_window",
                                   "shadow_sim_kept_per_window","expected_bv","expected_chain","keyed_row_match","best_row_match"),[windows,*vals])))
    return {"scale_events":len(leases),"scale_peak_mapped_bytes":max((r["mapped"] for r in leases),default=None),
            "scale_reserved_bytes":max((r["reserved"] for r in leases),default=None),
            "scale_last_mapped_bytes":leases[-1]["mapped"] if leases else None,
            "scale_timings":{kind:{"events":len(ms),"p50_ms":B.percentile(ms,.5),"p95_ms":B.percentile(ms,.95)}
                             for kind in ("acquire","release") for ms in [[r["ms"] for r in leases if r["kind"]==kind]]},
            "shadow_windows_last":shadow[-1] if shadow else None,
            "shadow_updates":len(shadow),"rejected_lines":rejected,
            "caveats":["Scale events cover the experimental scale arena only; full reserve still charged.",
                       "Shadow uses keyed drafts and leaves actual picks unchanged; counterfactual statistics are not proof of active hybrid BV's sampling law or speedup.",
                       "No timing data is fabricated for paths not reached."]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("log");p.add_argument("--json-out")
    a=p.parse_args();r=summarize(Path(a.log).read_text(errors="replace"))
    print(json.dumps(r,indent=2))
    if a.json_out:B.atomic_json(a.json_out,r)
    return 0 if r["scale_events"] or r["shadow_updates"] else 3

if __name__=="__main__":raise SystemExit(main())
