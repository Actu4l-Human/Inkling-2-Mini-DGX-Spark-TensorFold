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
