# p70-v3 next optimization cycle

Reference: unbound-perf-p70-v3 at 9a56839; engine 53b1edcd8955. The repeated FCFS ABBA comparison yielded 181.24 wall tok/s at 8x12K versus 172.13; mean session median TTFT 11.25 s vs 16.06 s. All selected 12 checks passed, including 200K retrieval and 12 executable code cases. This is selected validation, not full qualification.

## P0 — use the existing binary
```bash
bash tests/config-test.sh
scripts/perf-campaign.sh pricing --plan
scripts/perf-campaign.sh pricing --execute
```

The two new combined profiles enable v3 prefill/decode, shared FP8 pages, FCFS 4096, and either shared pricing alone or adaptive pricing. The previous candidate remains unchanged.

## P0/P1 — calibration
```bash
scripts/perf-campaign.sh trace --plan
scripts/perf-campaign.sh trace --execute
# Select the actual new trace files from the SAME campaign/engine.
python3 tools/perf_v3_calibrate.py fit validation/perf/trace-v3-fcfs-depth-*.log --output validation/perf/v3-calibration.json
# Review coverage and candidate values before applying. Never reuse p50/p51.
PERF_CALIBRATION_JSON=validation/perf/v3-calibration.json scripts/perf-run.sh v3-fp8-fcfs-adaptive-covered --plan
PERF_CALIBRATION_JSON=validation/perf/v3-calibration.json scripts/perf-run.sh v3-fp8-fcfs-adaptive-covered --execute
```

The trace matrix sweeps depth caps (not guaranteed verify widths) across 1/2/4/8 streams and short/12K/32K prompts. Trace timings synchronize calls and are not throughput measurements. The report binds kernel/allocator/prefill tuning, checkpoint, GPU/driver, image and log hashes; incompatible trace inputs are rejected. Context curves use the existing strict coverage fallback; missing coverage may mean no candidate is selected. The global width-only fit is retained for inspection, not applied. The separate `v3-fp8-fcfs-adaptive-calibrated` profile uses reviewed child hold tables only, and requires both child candidates; sparse anchors may extrapolate, so qualify separately. Keep sampling and workload settings matched. Never source arbitrary env files.

## P1 — sustained long prompts and efficiency
```bash
scripts/perf-campaign.sh long --plan
scripts/perf-campaign.sh long --execute
```

32K and 64K at 1/4/8 streams and 128K at 1/2 streams. Actual prompt token counts include template and filler; these are approximate padding values. A 200K needle pass is not a 200K sustained throughput measurement. Report additional committed tokens per reported round, accepted drafts per round, rejected proposals per committed token and GPU seconds per token with telemetry coverage. These are API-level counters, not necessarily physical CUDA kernel invocation counts. Compare completed answers and latency, not acceptance alone.

## Qualification
Run selected correctness checks on every proposed promotion and full validation before a qualified deployment. Do not alter default production flags or use old calibrations across a new build.

## P2 — p71 engine experiments (not yet compiled or qualified)

The original p70-v3 engine and the launcher-only campaign implementation are preserved on `unbound-perf-p70-v3` and `unbound-perf-p70-campaigns`. The new patch 0071 uses image suffix `-p71-v3`; the p70 image is not overwritten. All additions default off.

| Profile | Change |
|---|---|
| v3-fp8-fcfs-compact-scales | Dense logical FP32 scale layout; physical pages leased only for live slots |
| trace-v3-fcfs-compact-scales | Also records per-lease map/release cost; diagnostic only |
| v3-fp8-fcfs-bv-baseline | Sparse top-k=20, keyed hybrid baseline |
| v3-fp8-fcfs-bv-shadow | DFlash2-only shadow statistics inside hybrid; actual picks remain keyed |
| v3-fp8-fcfs-context-moe | V2 below the absolute position threshold and V3 above (128-pair bit-equivalent implementations; default threshold 8192) |

### Compact scale allocator

The old dense whole-attention scale buffers remain logically contiguous with the same [slot][head][ring] indexing. The new VMM arena packs all heads within each visit/side plane, rounds only the plane boundary, and shares a physical boundary page across disjoint slot byte ranges by reference count. A slot is acquired before prompt restoration and forward, released only after stream synchronization, and partially acquired references are unwound on failure. Snapshots still copy scales verbatim; no scale quantization or change to CUDA strides. Full potential scale allocation is conservatively charged as scratch in the ledger, so reduced idle physical allocation is NOT an increase in advertised context admission.

At the observed 294912-position ring, 8 slots, 8 heads and 8 full visits, 2 MiB pages: dense scale storage is 1152 MiB; one slot requires 160 MiB of mapped scale pages. Actual CUDA granularity is discovered at load; boundary-page sharing and live slot order affect usage. These are geometry estimates, not measured memory savings or latency gains. Per-slot leasing can increase admission latency and must be measured.

### Hybrid Block Verification

Upstream active BV is still standalone DFlash2 only. The new shadow path attaches DFlash2 law telemetry to the hybrid backend only when statistics are enabled and active BV is disabled. It rejects non-keyed laws in the hybrid verifier, so stats do not replace actual tokens. Compare sparse baseline and shadow token hashes, exactness and acceptance by route. The shadow counterfactual is not a proof that active BV is valid under hybrid grants, copy proposals, context/adaptive scheduling or grammar constraints. Active hybrid BV remains blocked pending stopping-rule proof, distribution tests and quality qualification.

### Context-dependent prefill

Only the upstream bit-identical V2/V3 MoE implementations can switch by absolute prompt position. The FA2/loop/row-TC E2 accumulation order is held constant across chunk boundaries. Context-threshold gains are hypotheses, not measured results.

### Test
```bash
bash tests/config-test.sh && bash scripts/test-engine.sh
# Optional host tests using pinned Zig: bash scripts/test-engine.sh --host-tests
scripts/perf-campaign.sh p2 --plan
# First establish baseline compile and runtime.
PERF_STREAMS=1,4,8 PERF_PADS=0,12000 PERF_REPS=1 scripts/perf-run.sh v3-fp8-fcfs --execute
# Then qualify one P2 profile at a time, including exactness, prompt reuse,
# 32K/200K retrieval, slot churn and concurrent mixed prompts.
scripts/perf-campaign.sh p2 --execute
PERF_STREAMS=1,4,8 PERF_PADS=0,12000 PERF_TOKENS=512 PERF_BUDGET=128 scripts/perf-run.sh trace-v3-fcfs-compact-scales --execute
# Use the exact log path printed by the runner:
python3 tools/perf_p2_report.py validation/perf/TRACE.log
```
All P2 benchmark profiles use the existing completion/budget gate except diagnostic traces. No build or hardware qualification is implied by the source changes. Recollect calibration for p71; p70 calibration bundles are intentionally rejected on p71.
