# Upstream v3 integration — experimental
Pinned common engine: TensorFold dc2ca8a1785df6ee5c8489ee7cd18e29cf7b4568.
Upstream: MiaAI-Lab recipe v3 df1a5abc8a58aaab749863baf3e8b9f501d58936.
Previous tested fork: 229c788422f09f9e232b6165e1bd888b7e9a812b, image suffix -p51.
Patches 0001–0051 are retained byte-for-byte. Patches 0052–0069 carry unchanged hunks for files untouched by the fork after patch 0030. Patch 0070 reconciles the 16 shared files; upstream 0046 has only shared-file edits, so is contained in 0070. The result is 70 patches, not a claim of qualification. Build tag -p70-v3 preserves -p51.

## Safety and numerical scope
- All v3 switches are explicit opt-ins through the launcher; legacy profiles clear them. A p51-compat run on the combined binary is not guaranteed bit-identical to the actual p51 image.
- VCAP, BV and retimed DFlash2 prices are standalone DFlash2 experiments, not hybrid adaptive profiles. The engine gates VCAP and draft-law sampling away from hybrid. BF16x and hot vocabulary are separately selectable with hybrid.
- The sampled tail falls back for logprob and grammar-mask windows; BV does not operate on logprob windows. The graph key retains the sampled-head layout and LRU metadata.
- V2/V3 MoE tiles are prompt-only; the previous wide verification path remains distinct. FP8 expansion scratch is gated off for leased shared KV (engine and launcher). Direct native invocation outside the launcher can have upstream defaults; use the launcher.
- E2 attention and loop/row TC change summation order. Preserve the upstream chunk-invariance companion, but do not equate greedy checks or distributional exactness to full quality.
- Do not reuse p51 cost calibration on v3; built-in pricing comparisons are exploratory. Pure DFlash2 sparse BV uses top_k=20; full BV top_k=0. The benchmark records top_k and compares it as a workload dimension.

## Latest p51 evidence (Nov 29, 2026)
User-provided run on b4b63186f059: all selected quality checks including 200K needle, 24K DSpark exactness, budget, vision, tool calls and prompt reuse passed (PARTIAL selected PASS, not full qualification). The 12K eight-stream FCFS experiment reached 16.02–16.11 s median TTFT at 1024–8192 chunk settings, versus roughly 24 s stock in earlier runs; the workload matrix differed, so rerun matched arms. 4096 was the best observed single repetition (172.93 wall TPS, 16.017 s TTFT). Shared-costs yielded 177.70 wall TPS at 12K x8 in a three-repetition run, with a 16.89 tok/s minimum lane. Retain these as comparison references, not new defaults.

## Profiles and test order
```bash
bash tests/config-test.sh && bash scripts/test-engine.sh
# Optional pinned Zig host checks: bash scripts/test-engine.sh --host-tests
scripts/perf-run.sh p51-compat --plan
scripts/perf-run.sh v3-prefill --plan
# First build and smoke + compare a short workload.
PERF_STREAMS=1,4,8 PERF_PADS=0,12000 PERF_REPS=1 scripts/perf-run.sh p51-compat --execute
PERF_STREAMS=1,4,8 PERF_PADS=0,12000 PERF_REPS=1 scripts/perf-run.sh v3-prefill --execute
# Repeat matched A-B-B-A once stable; preserve raw JSON and .profile files.
```
| Profile | v3 change (other flags off) |
|---|---|
| p51-compat | FP8 shared hybrid, all v3 flags off |
| v3-prefill | attention V2/FA2, loop glue/TC, row TC, MoE V2/V3, CK8 3-stage, loop R1 |
| v3-decode | sampled tail, QKV3, native narrow FP8 |
| v3-bf16x | lossless head coding |
| v3-hotvocab | reduced DFlash2 head |
| v3-fp8-hybrid | prefill + decode groups, FP8 shared |
| v3-fp8-fcfs | combined groups + FCFS (4096 default) |
| v3-fp8-shared-costs | combined groups + legacy shared pricing |
| v3-fp8-adaptive | combined groups + experimental legacy adaptive prices |
| v3-full | prefill + decode + bf16x + hotvocab, no incompatible standalone planner or shared expansion |
| v3-dflash-base | 32K fixed FP8, standalone DFlash2 |
| v3-dflash-vcap | standalone VCAP |
| v3-dflash-bv | sparse BV, top_k=20 |
| v3-dflash-bv-full | full vocabulary BV, top_k=0 |
| v3-dflash-pricing | standalone VCAP/hotvocab/retimed pricing |
| v3-fp8-expand-fixed | fixed 32K FP8 + v3 prefill + expansion |

For a matched sparse-BV baseline, use v3-dflash-base with direct benchmark tool --top-k 20 on the running instance. Do not compare sparse and full-vocabulary arms as if identical. For each candidate run exactness (both draft modes), cache reuse at page boundaries, mixed lengths, long retrieval (32K/200K where configured), strict JSON, tool calls, vision, budget, logprobs, and code correctness. Validate numerical output across chunks and verify sampling-law tests before enabling BV. Inspect actual launcher .profile and startup logs; flags alone do not prove a kernel executed. 
