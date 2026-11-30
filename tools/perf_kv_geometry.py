#!/usr/bin/env python3
"""FP8 shared-KV layout feasibility study (not an engine implementation).
Based on mini_pages.zig's 128-element planes and mini_model.zig's FP8 scales.
"""
import argparse
import json
import math
import bench_agents as B

GIB=2**30

def ceildiv(a,b):return (a+b-1)//b

def geometry(rows,slots=8,visits=8,heads=8,page_mib=2):
    if rows<1 or slots<1 or visits<1 or heads<1 or page_mib not in (2,4):
        raise ValueError("positive dimensions, supported 2 or 4 MiB page assumption required")
    page=page_mib*2**20
    planes=visits*2*heads
    # A VMM plane must be page-aligned. FP8 codes and fp32 scales are
    # independent arrays, not interleaved 132-byte records.
    bf16_rpp=page//256;fp8_rpp=page//128;scale_rpp=page//4
    bf16=planes*ceildiv(rows,bf16_rpp)*page
    codes=planes*ceildiv(rows,fp8_rpp)*page
    scales=planes*ceildiv(rows,scale_rpp)*page
    packed_plane=ceildiv(slots*heads*rows*4,page)*page
    packed_ranges=[(i*heads*rows*4//page,ceildiv((i+1)*heads*rows*4,page)) for i in range(slots)]
    packed_by_active=[sum(1 for p in range(packed_plane//page) if any(lo<=p<hi for lo,hi in packed_ranges[:n]))*page*visits*2 for n in range(slots+1)]
    return {"positions_per_slot":rows,"slots":slots,"planes_per_slot":planes,"page_bytes":page,
            "positions_per_page":{"bf16":bf16_rpp,"fp8_codes":fp8_rpp,"fp32_scales":scale_rpp},
            "bf16_page_bytes_per_slot":bf16,"fp8_code_page_bytes_per_slot":codes,
            "fp8_scale_page_bytes_per_slot":scales,"fp8_separate_page_bytes_per_slot":codes+scales,
            "fp8_dense_scale_bytes_per_slot":planes*rows*4,
            "fp8_dense_lower_bound_bytes_per_slot":planes*rows*(128+4),
            "bf16_dense_bytes_per_slot":planes*rows*256,
            "required_ring_multiple_positions":{"bf16":bf16_rpp,"fp8_codes":fp8_rpp,"fp32_scales":scale_rpp},
            "all_slots_bf16_page_gib":bf16*slots/GIB,
            "all_slots_fp8_separate_page_gib":(codes+scales)*slots/GIB,
            "all_slots_fp8_codes_plus_dense_scales_gib":(codes+planes*rows*4)*slots/GIB,
            "packed_scale_reserved_bytes":packed_plane*visits*2,
            "packed_scale_bytes_by_first_n_active_slots":packed_by_active,
            "packed_scale_scope":"p71 model; dense stride, whole live slot leases; admission reserves all bytes; excludes snapshots",
            "scope":"Target's whole KV planes only. Excludes sliding rings, DSpark BF16 ring, allocator spare, zero page, graph scratch and snapshot COW."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--positions",default="4096,32768,131072,278528",type=B.positive_list)
    p.add_argument("--slots",default=8,type=int)
    p.add_argument("--page-mib",default=2,type=int,choices=[2,4])
    p.add_argument("--json-out")
    a=p.parse_args()
    rows=[geometry(x,a.slots,page_mib=a.page_mib) for x in a.positions]
    print("Positions     BF16 all slots    FP8 code+scale pages     FP8 codes+dense scales")
    for r in rows:print(f"{r['positions_per_slot']:9} {r['all_slots_bf16_page_gib']:18.3f} {r['all_slots_fp8_separate_page_gib']:23.3f} {r['all_slots_fp8_codes_plus_dense_scales_gib']:24.3f}")
    print("Geometry estimates only; not an admission estimate or a measured speedup.")
    if a.json_out:B.atomic_json(a.json_out,{"status":"GEOMETRY_ONLY","rows":rows})
    return 0
if __name__=="__main__":raise SystemExit(main())
