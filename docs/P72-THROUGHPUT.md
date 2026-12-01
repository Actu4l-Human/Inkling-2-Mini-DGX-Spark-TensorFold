# p72: sustained 200+ tok/s on one DGX Spark

## Target and reference

The target is **aggregate wall-clock throughput of at least 200 completion tokens/s in every confirmed repetition** of the existing 8-stream, approximately 12K-padded coding workload (8192 maximum completion tokens, 1024 reasoning budget, temperature .6, top_k 0, effort .2, replay, fixed seed). Completion tokens include reasoning. This is not per-stream TPS or the fastest individual sample. A separate quality qualification is required.

p70-v3 delivered 181.24 median wall tok/s and 11.25 s representative TTFT in the repeated FCFS comparison. p71 built and completed the initial combined pricing matrix, with 179.90 shared-cost and 180.60 adaptive 8x12K wall TPS (one repetition); its longer pricing campaign was not complete at the last captured checkpoint. p71 is preserved at `unbound-perf-p71-v3` / 620b677. p72 is a new experimental image, `tensorfold-inkling2-perf:c4-dc2ca8a-p72-v3`.

## Patch 0072

- Compact DSpark head: retain every row of the full bidirectional eight-row draft block, but project only rows needed by the largest grant in a batched hold (and the requested prefix in a lone hold). Use dead residual scratch for the compact activation view; preplan intermediate GEMM workspace for the whole width envelope. The batch still computes a uniform number of head rows per stream, not the sum of individual grants.
- Inactive draft walks: when a lane finishes its requested depth, avoid its unused recurrent-state and top-pick launches. The dense vocab walk still uses the same lane indexing and reads the last initialized latent for inactive lanes.
- Batched committed DSpark absorb: only distinct, contiguous non-prompt commits of at most eight rows per stream enter the coalesced path. Fuse per-stream taps, pack three layer-major batches within existing absorb scratch, project each layer's context K/V once across all streams, scatter to each stream's existing cache using the original positional/RoPE kernel. Prompts, gaps, rewinds, duplicates and unsupported geometry fall back to original serial absorption.
- Wide NVFP4 V3 verification: use the existing 128-pair prompt MoE implementation for eligible verification rounds. Selection is by static row count (default threshold 32), not dynamic route data or context. Rank-ordered activation buffers use the same grouped plan and existing scratch. This changes target activation precision relative to narrow W4A16; do NOT assume greedy parity across different verify widths or that sampled answers remain identical.
- Persistent V3 raster: cap launch grid (default 384 CTAs) and distribute the device-generated actual expert/column work count across CTAs without a CPU round-trip. Drain asynchronous copies and synchronize shared memory reuse between tasks; no split-K reduction, new weight representation, dynamic graph key or dependency on Humming/vLLM. This is an independent adaptation of persistent grouped scheduling principles, inspired by [Humming v0.1.19](https://github.com/vllm-project/humming/tree/v0.1.19) and [vLLM #70823](https://github.com/vllm-project/vllm/pull/70823). No Humming source imported.
- Draft math may change slightly with different GEMM widths, but the target still verifies every draft. Verify V3 itself changes target math; keep it separately selectable and reject if quality/exactness fails.

All new flags default off. Existing p71 feature flags (scale leases, hybrid BV shadow, context MoE) remain isolated and off in the p72 target campaign. No active hybrid BV, distributed execution, hidden reduction of thinking budget, shortened context, increased KV admission or model change.

## Profiles

All p72 profiles use the same shared FP8, hybrid drafter, FCFS, v3 prefill/decode and shared-cost reference.

| Profile | Change |
|---|---|
| p72-ref | p71-style reference on p72 binary, new flags off |
| p72-dspark-head | compact head + skip inactive |
| p72-dspark-absorb | batched committed context ingestion |
| p72-dspark | both draft-side groups (first correctness candidate) |
| p72-wide-v3 | V3 verify, uncapped grid |
| p72-persistent | V3 verify, persistent grid |
| p72-200 | combined draft-side + persistent wide V3 |
| p72-200-adaptive | combined + adaptive pricing |
| p72-200-plus | combined + graph LRU, pair FP8 attention, fused MoE/conv |
| p72-lru / p72-pair / p72-fused / p72-bf16x | existing isolated optional optimizations |
| p72-200-covered | combined + reviewed strict context pricing |
| p72-200-calibrated | combined + reviewed child hold curves |
| kprof-p72-ref-verify/hold/absorb and kprof-p72-verify/hold/absorb | matched phase diagnostics; disable graphs |
| trace-v3-fcfs-p72 | v3 context/hold calibration with combined new kernel flags |

## Test order

```bash
cd ~/Inkling-2-Mini-Perf
git pull --ff-only
bash tests/config-test.sh && bash scripts/test-engine.sh
scripts/perf-200.sh screen --plan
# Start with the unchanged reference, then verify the draft-only path.
PERF_STREAMS=8 PERF_PADS=12000 PERF_REPS=1 PERF_TOKENS=8192 PERF_BUDGET=1024 scripts/perf-run.sh p72-ref --execute
PERF_STREAMS=8 PERF_PADS=12000 PERF_REPS=1 PERF_TOKENS=8192 PERF_BUDGET=1024 scripts/perf-run.sh p72-dspark --execute
# Profile and compare individual changes rather than assuming they add.
scripts/perf-200.sh screen --execute
```

The screening campaign preserves a unique manifest and ranks complete matched reports. A single screening session never qualifies a profile. After screening, run correctness before selecting any candidate. For the selected profile:

```bash
# e.g. select p72-dspark or p72-200 based on screen results.
scripts/perf-200.sh confirm --execute p72-200
```

The A-B-B-A comparison requires at least three reps per session, matched workload/prompt hashes and lengths, cache ratio within 0.5 percentage points, distinct local container identities, same engine/checkpoint/tool/image/driver and identical repeated-arm settings. The gate returns code 3 for below-target (raw evidence preserved). It checks minimum TPS across all six candidate repetitions, not peak TPS or median alone; reports median, TTFT, tail decode, completed answers/min and output length to detect output drift. A performance pass is not a claim of semantic quality. Run selected full-profile validation on the currently running candidate (the ABBA ends with the reference, so restart the winning candidate), then the full suite before promotion.

```bash
# Vary a single dispatch parameter; keep the fixed workload.
for width in 16 24 32 40 48; do
    PERF_STREAMS=8 PERF_PADS=12000 PERF_REPS=1 PERF_VERIFY_MOE_MIN_ROWS="$width" scripts/perf-run.sh p72-persistent --execute || break
done
for ctas in 96 192 384 768; do
    PERF_STREAMS=8 PERF_PADS=12000 PERF_REPS=1 PERF_VERIFY_MOE_CTAS="$ctas" scripts/perf-run.sh p72-persistent --execute || break
done
scripts/perf-200.sh profile --execute
```

Diagnostic phase timings are not end-to-end TPS. Use `tools/perf_kernels.py` with the exact printed .log path and check the persistent symbols actually ran. If the wide path is slower or changes target behavior unacceptably, retain the draft-only improvements. Small tiles can underutilize tensor cores, and persistent scheduling can increase tail latency.

## Recalibration and quality

Do not reuse p51/p70/p71 cost tables. The new compact/batched paths and different verify kernel change timing; run a fresh trace campaign with the same winning threshold/CTA settings:

```bash
scripts/perf-200.sh trace --execute
# Select ONLY fresh trace-v3-fcfs-p72-*.log files from this exact campaign.
python3 tools/perf_v3_calibrate.py fit validation/perf/trace-v3-fcfs-p72-*.log --output validation/perf/p72-calibration.json
PERF_CALIBRATION_JSON=validation/perf/p72-calibration.json scripts/perf-run.sh p72-200-covered --plan
```

Apply only after reviewing measured width coverage. The hold table candidate profile requires both children; strict contextual pricing falls back if the entire row interval is unmeasured. Capture the actual kernel and calibration fingerprint; insufficient data means no qualified curve.

After candidate startup, use:

```bash
export API_URL=http://127.0.0.1:8889 MODEL=Inkling-2-Mini-Unbound
python3 tools/validate.py --profile full --container-name inkling2-mini-perf \
    --only exact_short,exact_dspark_3k,exact_dspark_24k,needle_32k,needle_200k,budget_short,budget_long,vision,strict_json,tool_calls,prompt_reuse,code_correctness \
    --output "validation/perf/p72-quality-$(date -u +%Y%m%dT%H%M%SZ).json"
```

Also compare draft-on/off and concurrency modes, prompt reuse, mixed context, structured output/logprobs and sustained 32K/64K/128K serving. The draft-only profile is preferable if the target wide path fails exactness. No native compilation, GPU results or 200 tok/s achievement are asserted until measured.
