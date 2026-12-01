<h1 align="center">Inkling 2 Mini on one DGX Spark (TensorFold)</h1>

<p align="center">
  <sub>by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a></sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
</p>

<p align="center">
  <img src=".github/spark.webp" alt="Inkling 2 Mini on DGX Spark (TensorFold)" width="100%" />
</p>

Serve **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** on a single **NVIDIA DGX Spark** (GB10, `sm_121`, 128 GB
unified memory) through an OpenAI-compatible API (plus a `/v1/messages` Messages-format endpoint). It runs [TensorFold](https://github.com/ashhart/TensorFold)'s Zig engine
(`tensorfold-native`, Jürgen Schmied's Inkling 2 Mini CUDA engine at [PR #4441](https://github.com/ashhart/TensorFold/pull/4441), commit
`dc2ca8a1`) plus `patches/0001`–`0040` in NVIDIA's PyTorch container. It has native CUDA vision (`inkling2_vision`: PNG, JPEG, WebP) and
structured output and tool calling (`libtfgrammar.so`).

- **Model:** a looped mixture of experts.
  - 26.4B parameters in total, 3.4B active (~5.4B effective).
  - 24 physical layers; the middle 12 run 3×, so a token takes 48 visits.
  - Each layer routes a token to 8 of 128 experts.
  - Attention: 40 visits use a 1,024-token sliding window, 8 attend the whole context.
  - Vision: a 23-layer `inkling2_vision` ViT encoder (0.59 GiB bf16).
  - Checkpoint: NVIDIA ModelOpt, with NVFP4 experts (layers 0–19) and MXFP8 (20–23). Its bf16 MTP module (`mtp.safetensors`) is the DSpark
    drafter (`DRAFTER=dspark`).
- **Default drafter:** [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), a DFlash 2 block-diffusion
  draft model (5 layers, 0.49B parameters, Apache-2.0).
  - Pinned at revision `4f9088ea`, downloaded into `$HOME/models/hf/Inkling-2-Mini-DFlash2` by `scripts/fetch.sh drafter` (~1 GB), then
    SHA-256 verified.
  - One pass drafts a block of 7 tokens. It reads the target's visits 5, 23, 41 and the final norm, keeps each position's 16 best tokens from
    the target's head, and its candidate selector picks one path. Sampled requests pick with the target sampler's own keyed noise.
  - Patch `0018` runs it natively in the engine (`--drafter /models/draft`). The target verifies every draft, so replies are unchanged.
- **Default checkpoint:** upstream `thinkingmachines/Inkling-2-Mini`.
  - Pinned at revision `7a67ae23` and downloaded into `$HOME/models/hf/Inkling-2-Mini` by `scripts/fetch.sh`, then SHA-256 verified.
  - `RERISKED=1` serves a local [`Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked) folder instead. It is
    never downloaded automatically. It is a behaviorally modified derivative with most safety refusals removed, so treat its output as
    untrusted data.
  - Blackfrost's [deployment kit](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked/blob/main/deployment-kit/AGENT_INSTRUCTIONS.md)
    ships only for vLLM. This recipe matches it on TensorFold: vLLM's `reasoning_effort` and `reasoning` output field, the SHA-256 checks, and
    the readiness gate.
- **Default serving config:**
  - **262,144** tokens a stream (the model's limit is 1,048,576) and **8** concurrent streams.
  - `fp8` KV cache, the DFlash2 drafter (`DRAFTS=1`, `DRAFTER=dflash2`) and native CUDA vision (`VISION=1`).
  - Structured output and `tool_choice`.
  - FP8 attention projections (`TF_INKLING2_ATTN_FP8=1`), Blackwell native FP4/MXFP8 prefill tensor cores (`TF_INKLING2_PREFILL_TC=1`), and FP8 tensor-core prompt attention projections (`TF_INKLING2_ATTN_FP8_TC=1`).
- **One command:** `./start.sh` downloads the weights, builds the `sm_121` image on the first run and starts the server; `./stop.sh` stops it.

## Performance

### sparkDash (DFlash2, patches `0001`–`0040`)

Measured with [sparkDash](https://github.com/MiaAI-Lab/sparkDash/) on one **NVIDIA DGX Spark** (GB10, `sm_121`). Settings:
`Inkling-2-Mini-Derisked`, `CONTEXT=262144`, `PARALLEL=8`, `KV_DTYPE=fp8`, `DRAFTS=1` (`DRAFTER=dflash2`), `TF_INKLING2_ATTN_FP8=1`,
`TF_INKLING2_PREFILL_TC=1`, `TF_INKLING2_ATTN_FP8_TC=1`.

#### Prefill

| Context | tok/s | TTFT | Prompt tokens |
| --- | ---: | ---: | ---: |
| 4k | **4,344.1 tok/s** | 1.12 s | 4,133 |
| 8k | **4,043.1 tok/s** | 2.20 s | 8,225 |
| 16k | **3,918.3 tok/s** | 4.36 s | 16,414 |
| 32k | **3,772.3 tok/s** | 8.86 s | 32,800 |
| 64k | **3,464.4 tok/s** | 19.09 s | 65,570 |
| 128k | **2,977.7 tok/s** | 44.20 s | 131,106 |

#### Decode (Prose, `temp 0.7` · thinking on · `top_k 20` · DFlash2 drafts)

| Streams | Prose agg | Prose / stream | TTFT |
| --- | ---: | ---: | ---: |
| ×1 | **64.3 tok/s** | 64.3 tok/s | 71 ms |
| ×2 | **99.0 tok/s** | 50.1 tok/s | 306 ms |
| ×4 | **128.5 tok/s** | 34.6 tok/s | 376 ms |
| ×8 | **196.4 tok/s** | 26.0 tok/s | 722 ms |

### DFlash2 vs DSpark decode

Same engine build (patches `0001`–`0018`) and server settings on one DGX Spark, only `--drafter` changed: `Inkling-2-Mini-Derisked`,
`CONTEXT=262144`, `PARALLEL=8`, `KV_DTYPE=fp8`, `TF_INKLING2_ATTN_FP8=1`, `TF_INKLING2_PREFILL_TC=1`, thinking on. Requests: `temperature 0.7`,
`top_k 20`, 512 tokens, eight different prompts. Aggregate decode tok/s (sum of the streams' decode rates), median of 2 runs.

| Streams | Prose DSpark | Prose **DFlash2** | Code DSpark | Code **DFlash2** |
| --- | ---: | ---: | ---: | ---: |
| ×1 | 46.3 | **52.1** (+13%) | 54.4 | **74.3** (+37%) |
| ×2 | 68.0 | **84.6** (+24%) | 63.4 | **111.1** (+75%) |
| ×4 | 96.6 | **115.6** (+20%) | 129.2 | **159.2** (+23%) |
| ×8 | 136.5 | **168.1** (+23%) | 190.0 | **237.5** (+25%) |

- **Tokens a round** at ×1–×8 (the drafter before its NVFP4 head and chances): **2.48** for DFlash2 (59.7% of drafts accepted), 1.75 for DSpark
  (51.7%).
- **Greedy, thinking off** (`temperature 0`, 1,024 tokens), the same harness: one stream does 106.7 tok/s on code and 65.1 on prose, two
  streams 154.0 and 97.6, six streams 243.3 and 163.3.
- **The NVFP4 head and calibrated chances** (after [tonyd2wild](https://github.com/tonyd2wild)'s patch, see Credits) add +33% (code) and +18% (prose) for one greedy stream and +20%
  (code) for one stream at `temperature 0.7`. With two streams or more they change nothing; that's where the chances switch off.

### sparkDash (DSpark)

Measured with [sparkDash](https://github.com/MiaAI-Lab/sparkDash/) before DFlash2, on one **NVIDIA DGX Spark** (GB10, `sm_121`). Settings:
`Inkling-2-Mini`, `CONTEXT=262144`, `PARALLEL=8`, `KV_DTYPE=fp8`, `DRAFTS=1` (DSpark), `TF_INKLING2_ATTN_FP8=1`, `TF_INKLING2_PREFILL_TC=1`.
Prefill doesn't depend on the drafter.

#### Prefill

| Context | tok/s | TTFT | Prompt tokens |
| --- | ---: | ---: | ---: |
| 4k | **3,497.1 tok/s** | 1.34 s | 4,131 |
| 8k | **3,343.6 tok/s** | 2.62 s | 8,224 |
| 16k | **3,252.5 tok/s** | 5.21 s | 16,415 |
| 32k | **3,072.2 tok/s** | 10.84 s | 32,802 |
| 64k | **2,749.6 tok/s** | 24.01 s | 65,573 |
| 128k | **2,267.3 tok/s** | 57.99 s | 131,106 |

#### Decode (`temp 0.7` · thinking on · `top_k 20` · DSpark drafts)

| Streams | Prose agg | Prose / stream | Prose TTFT | Code agg | Code / stream | Code TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ×1 | **48.3 tok/s** | 48.3 tok/s | 71 ms | **56.1 tok/s** | 56.1 tok/s | 183 ms |
| ×2 | **74.9 tok/s** | 37.6 tok/s | 312 ms | **86.5 tok/s** | 46.5 tok/s | 216 ms |
| ×4 | **106.1 tok/s** | 27.9 tok/s | 366 ms | **108.5 tok/s** | 31.6 tok/s | 407 ms |
| ×8 | **145.0 tok/s** | 20.1 tok/s | 697 ms | **149.4 tok/s** | 24.6 tok/s | 755 ms |

## Checks

**DFlash2 (patches `0001`–`0018`, `DRAFTER=dflash2`)**, with the defaults (`CONTEXT=262144`, `PARALLEL=8`, `KV_DTYPE=fp8`, `DRAFTS=1`). The image
`./start.sh` built served the live checks:

- **`tools/exact.py`**: **PASS** at pads 0, 3k and 24k (551–594 drafts accepted). Serial drafted, `"draft": false` and 6-way concurrent replies
  match on every prompt. The live image repeated it at 3k.
- **`tools/prompt_reuse.py`** (30k, 4 follow-up turns, another conversation in between): **PASS**. Each follow-up reused 99.4%–99.5% of its
  prompt, with a 0.22 s warm prefill.
- **200k-token needle** (199,951 prompt tokens, `max_tokens=512`): **PASS** at 10% and 90% depth (`warm-library-4557`). These ran with the
  prompt resumed from the cache, which drafts from a context that starts mid-prompt.
- **Structured output and `tool_choice`** (live image): **PASS**, 10/10. Covers `json_schema` (greedy, sampled, thinking off), `json_object`,
  `required`, a named function, `auto`, `guided_regex` and `guided_choice`.
- **Vision** (live image, `VISION=1`): **PASS**. Three PNGs drafted equal `"draft": false`, and 4 requests at once equal serial ones.
- Startup smoke test and the Derisked readiness check: **PASS**.

**DSpark (patches `0001`–`0017`)**, the same defaults:

- **`tools/exact.py`** (pads 0, 3k and 24k): **PASS**. Every prompt matches across serial drafted, `"draft": false` and 6-way concurrent replies
  (494–503 drafts accepted).
- **`tools/prompt_reuse.py`** (30k, 4 follow-up turns, another conversation in between): **PASS**. Each follow-up reused 99.4%–99.5% of its prompt
  from the cache, with a 0.22 s warm prefill.
- **200k-token needle in a haystack** (199,951 prompt tokens, `max_tokens=512`): **PASS** at 10%, 50% and 90% depth (`warm-library-4557`; ~106 s
  cold prefill).
- **Structured output and `tool_choice`**: **PASS**, 10/10, with valid JSON and tool calls across greedy and sampled draws, and no HTTP 500s.
  Covers `json_schema`, `json_object`, `guided_regex`, `guided_choice`, `required` and a named function.
- **Vision**: **PASS**, 17/17.
  - PNG: solid colour, RGBA alpha, two images in order, and a 3000×2000 image (downscaled).
  - JPEG: text, shapes and EXIF orientation. WebP: text.
  - Images with `json_schema` and with `tool_choice: "required"`.
  - Streamed replies equal whole ones, drafted equal `"draft": false`, 4 requests at once.
  - A corrupt image returns HTTP 400.
- **Lossy defaults, task accuracy:** a 734-problem set covers arithmetic, word problems, code tracing, logic, record lookups at 8k–120k tokens
  and two-record sums. It scored **732/734** with `TF_INKLING2_PREFILL_TC=1` and with `0`. Teacher-forced top-1 agreement of the tensor-core
  prefill with the exact path is 96.3%.

## Requirements

- An **NVIDIA DGX Spark** (or another GB10 system with 128 GB of unified memory, aarch64), with nothing else large in memory.
  - Loading takes about 25 GiB, and each stream holds its whole window from the start.
  - `start.sh` stops before launching when `MemAvailable` is below what the settings need (`MEM_NEED_GIB`; `MEM_CHECK=0` starts anyway).
- Docker with the NVIDIA Container Toolkit, and your user in the `docker` group.
- ~40 GB free under Docker's root for the image, plus ~20 GB for the checkpoint and ~1 GB for the DFlash2 draft model.


## Unbound-perf — experimental, not qualified

**Recipe v3 integrated (patches 0052–0070):** upstream `df1a5ab` is reconciled with the p51 engine; the new image is `tensorfold-inkling2-perf:c4-dc2ca8a-p70-v3`. All v3 launcher flags default off; `p51-compat` selects the previous FP8 workload configuration. The original integrated image was qualified in selected tests, including v3 + FCFS at 11.25 s representative 8×12K TTFT and 181.24 wall tok/s over six repetitions. The p71 experiments are documented in [next optimization cycle](docs/P70-NEXT.md). The p72 engine targets sustained 200+ aggregate tok/s with compact DSpark heads, batched committed context ingestion and persistent wide NVFP4 verification. See [p72 throughput campaign](docs/P72-THROUGHPUT.md). Prior p70/p71 images and branches are preserved. See [integration notes and test order](docs/V3-INTEGRATION.md).

The first 41 engine patches are identical to the qualified source. Patches 0042 and 0043 built successfully on the Spark and adaptive quick/mixed tests passed. Patches 0044–0050 are new experimental prototypes. Do not replace the qualified image or deployment; defaults for the experimental branch use a separate image tag, container, port and state directory. The stable reference is `unbound-next` (qualified source `4312b5d`, documentation/profile freeze plus updated configuration test).


### Patch 0051: conservative contextual pricing and next experiments (unqualified)

The new experimental image ends in **-p51**; the benchmarked -p50 image remains separately tagged. The baseline still uses BF16 shared KV and no adaptive/contextual pricing. Patch 0051 retains dynamic verification row caps even when a contextual curve is selected. Contextual target timings remain absolute; the legacy residual target timing adjustment is not added a second time. The opt-in covered variant rejects a curve unless its measured first/last widths enclose the entire proposed allocation interval. Mixed contexts or missing coverage fall back to ordinary adaptive pricing; interpolation inside measured anchors is still allowed. Trace variants record curve selection, range coverage and fallbacks (diagnostic only, not throughput).

The November 29 Spark runs found 256K FP8 shared KV 174.15 vs 164.06 wall TPS at 12K padding/eight streams (three-repetition medians), with 5.31 vs 9.28 GiB reported KV per full window. Context-aware pricing in p50 improved acceptance but regressed concurrent TPS. These are preliminary throughput results, not quality qualification.

New opt-in runner profiles:
- `fp8-shared-costs`, `fp8-adaptive` and `fp8-shared-pair-256k`: independently isolate pricing/paired decode with 256K FP8 shared KV.
- `adaptive-context-covered` and `fp8-adaptive-context-covered`: require a separately reviewed matching calibration; ordinary `adaptive-context` and `fp8-adaptive-context` retain cap-aware pricing without strict coverage.
- `trace-adaptive`, `trace-fp8`, `trace-fp8-adaptive`, `trace-context`, `trace-fp8-context`: diagnostic runs, with context variants requiring a reviewed curve; never compare their TPS to uninstrumented runs. Calibration JSON includes measured width coverage and, when available, context-policy hit/fallback counts.
- `prefill-fcfs`, `fp8-prefill-fcfs`: expose upstream FCFS chunk scheduling via `PERF_PREFILL_TOKENS` (512/1024/2048/4096/8192); effective chunking depends on the engine and active decoders. `prefill-short` exposes `PERF_PREFILL_SHORT_ROWS` and `PERF_PREFILL_SHORT_BURST`. These are scheduling experiments, not claimed TTFT gains.
- `PERF_CACHE_MODE` (cold/warm/both/replay), `PERF_EFFORT`, `PERF_SEED` and `PERF_WORKLOAD` (code/prose) make cold-cache and higher-effort runs repeatable. Defaults are unchanged. Summary JSON now includes repetition ranges, output lengths, answers/min, prefill and tail TTFT.

Before GPU testing: run `bash tests/config-test.sh` and `bash scripts/test-engine.sh` (optionally `--host-tests` with the pinned Zig). Then test existing baseline/FP8 quality and independently compare FP8 shared vs FP8 adaptive in A-B-B-A order. Refit context curves for p51 and each KV/kernel combination; do not reuse p50 BF16 curves for FP8. Keep the qualified deployment unchanged until correctness, memory admission and representative long-context workload gates pass.

### P0–P2 development: patches 0044–0050 (historical experiments)

The previously tested 43-patch image (recipe hash 532dcecf2ab2) is retained. The earlier experimental image tag ended in **-p50**; p51 uses a separate tag. The running container is not changed by a Git pull. All new paths are off in the baseline profile.

| Patch | Actual implementation | Gate |
|---|---|---|
| 0044 | Phase-selective CUDA event profiling, context positions and sampling mode in verify traces | Diagnostic only |
| 0045 | Reuse existing grouped W4A4 block-scaled TC experts for wide NVFP4 verification | Opt-in row threshold (16–64); precision-changing |
| 0046 | Independent W8A8 MXFP8 wide verification dispatch | Opt-in row threshold (16–64); precision-changing |
| 0047 | Target global FP8 code VMM pages, private dense fp32 scales, complete prefix-scale snapshots, updated alignment and accounting | Opt-in; compare against fixed FP8 |
| 0048 | Separate native e4m3x2 pair unpack entry for FP8 multi-lane decode attention | Opt-in; intended to preserve fixed-FP8 arithmetic |
| 0049 | Fused slot-order expert weighted reduction + BF16 rounding + static MLP conv/residual/history | Opt-in; intended exactness |
| 0050 | Context/active-stream/sampling bucket-specific target costs and per-child adaptive proposal allocation | Opt-in reviewed calibration; mixed-bucket fallback |

These are source prototypes; the 50-patch stack has not been built or qualified on a Spark. Native code/scale sharing in 0047 is intentionally asymmetric: FP8 codes are paged and shared, scales remain dense per slot and copied into snapshots. Compact independently shared scale pages are **not** implemented. 0045/0046 reuse the existing native prompt TC kernels rather than providing newly optimized expert tile kernels. Wide dispatch can change logits both through activation precision and BF16 output rounding, and may produce different tokens at different batch widths. Do not weaken the exactness gate to claim a qualified profile.

#### Build and qualification sequence

Before changing the running server, complete the current test and preserve its reports. From the existing performance worktree:

```bash
git pull --ff-only
bash tests/config-test.sh
bash scripts/test-engine.sh
# Optional with the pinned host Zig compiler:
bash scripts/test-engine.sh --host-tests

# First confirm 50-patch baseline behavior, all new controls off.
PERF_STREAMS=1,8 PERF_PADS=0,12000 PERF_REPS=1 scripts/perf-run.sh baseline --execute

API_URL=http://127.0.0.1:8889 python3 tools/validate.py \
  --container-name inkling2-mini-perf --profile quick \
  --output validation/perf/quick-p50-baseline.json
```

For any exactness-preserving candidate, run the same quick qualification and mixed-agent check before promotion. The final candidate must pass the full 16-check qualification and matched A/B performance tests. Keep the 41-patch branch unchanged. Wide TC or FP8 precision changes must be labeled as distinct numerical profiles; failed token exactness is not a successful optimization of the original numerical profile. The benchmark runner now exits nonzero on incomplete/budget-invalid/nonmeasured normal workloads, but intentionally permits diagnostic truncation.

#### Isolated kernel experiments

```bash
export PERF_STREAMS=4,8 PERF_PADS=0,12000 PERF_REPS=2
scripts/perf-run.sh fused-moe --execute
scripts/perf-run.sh wide-nvfp4 --execute
scripts/perf-run.sh wide-mxfp8 --execute
# Only combine after individual experiments:
scripts/perf-run.sh wide-tc --execute
scripts/perf-run.sh wide-tc-fused --execute
```

PERF_TC_MIN_ROWS controls the wide threshold (default 32). Precision-changing profiles may fail existing exactness checks even when the model is usable; keep all controls off for the known numeric baseline. The fused reduction/conv path retains the original intermediate BF16 round, does not change the expert gate/up math, and records rounded inputs in the rollback history.

#### FP8 code-page experiments

```bash
export PERF_STREAMS=8 PERF_PADS=12000 PERF_REPS=2
scripts/perf-run.sh fp8-fixed --execute
scripts/perf-run.sh fp8-shared-32k --execute
scripts/perf-run.sh fp8-fixed-pair --execute
scripts/perf-run.sh fp8-shared-pair --execute
# Only after matched 32K tests and qualification:
scripts/perf-run.sh fp8-shared --execute
```

The FP8 shared profile needs both SHARED_KV=1 and TF_INKLING2_PERF_FP8_PAGES=1. Native memory accounting remains authoritative; the launcher reserves extra fixed scale storage in its estimate. Test the boundaries around 16,384 code positions per 2 MiB page and warm prefix reuse beyond them. Validate long-context, forced reasoning close, vision, tool calls and snapshot eviction. A single DP engine has no guarantee of eight full 256K windows.

#### Phase and context calibration

```bash
PERF_STREAMS=8 PERF_PADS=12000 PERF_TOKENS=1024 PERF_BUDGET=128 PERF_REPS=1 \
  scripts/perf-run.sh kprof-verify --execute
python3 tools/perf_kernels.py "$(ls -t validation/perf/kprof-verify-*.log | head -1)" \
  --expect-phase verify --skip-windows 0 --json-out validation/perf/p50-target-kernels.json

PERF_STREAMS=8 PERF_PADS=12000 PERF_TOKENS=1024 PERF_BUDGET=128 PERF_REPS=1 \
  scripts/perf-run.sh trace --execute
python3 tools/perf_calibrate.py "$(ls -t validation/perf/trace-*.log | head -1)" \
  --verify-streams 8 --context-only --json-out validation/perf/p50-context.json
# Inspect candidate data before use; optional jq extraction, not sourcing a file:
export PERF_CONTEXT_MS="$(jq -er '.env_candidates.TF_INKLING2_PERF_CONTEXT_MS' validation/perf/p50-context.json)"
scripts/perf-run.sh adaptive-context --execute
```

Run separate kprof-prefill, kprof-hold, kprof-absorb, kprof-read and kprof-rollback profiles as needed. A selected phase has fewer launches; PERF_KPROF_EVERY can be reduced to produce more complete windows. Profiling disables CUDA graphs, so timing is diagnostic. Trace costs include the synchronized target verification boundary, and new context curves require at least three observed widths in a group. They use bounded ratios relative to baseline prices, interpolate rather than replace isolated widths, and retain monotone estimated prices. Calibration identity: active count, maximum-context bucket (4096, 8192, 16384, ...), sampled/greedy mode. A batch spanning multiple buckets uses the old policy. Adaptive-context intentionally disables online row learning and global verification overrides; a separate adaptive-calibrated profile accepts explicitly reviewed PERF_VERIFY_MS, PERF_DFLASH_HOLD_MS, PERF_DSPARK_HOLD_MS for legacy experiments. Do not apply the prior 43-patch sparse timing files as new context curves.

The latest 43-patch experiments completed normally: adaptive quick 10/10, mixed 16/16; eight-lane median decode about 35.76 (short) and 25.33 (12K), similar to static shared costs (35.62 / 25.28). Adaptive-learn regressed aggregate throughput and worst-lane TPS; LRU showed no clear improvement. Neither is promoted. Kernel profiling (mixed phases) found substantial NVFP4 expert and attention cost, motivating the above prototypes. These measurements do not establish the new patch speeds.


### Development tracks

| Priority | Work item | Status |
|---|---|---|
| P0 | Per-lane/depth metrics | Implemented: actual per-request decode TPS, minimum/p10/median, tokens per round, raw depth counters, prompt hashes and provenance |
| P0 | Runtime price calibration | Prototype: opt-in existing row-cost learning, synchronized child-hold timings and measured width/hold overrides |
| P0 | Separate drafter costs | Prototype: per-hybrid-child hold curve, added for the actual group of proposed neural drafts; fallback to native policy when metadata is absent |
| P1 | Adaptive verification/hold depth | Prototype: optimize proposal-prefix expected tokens/ms against measured target row costs and both hold curves; preserve target verifier and mandatory rows; periodic upstream-policy exploration |
| P1 | CUDA graph optimization | Prototype: exact-key LRU vs FIFO with hit/miss/eviction counters; no fake/padded rows |
| P1 | FP8 shared KV paging | 0047 prototype: shared code planes and dense private scale snapshots; compact shared scale pages remain outstanding |
| P2 | NVFP4/MXFP8 fused decode | 0045/0046 wide TC dispatch and 0049 fused MoE/convolution prototype; independent numerical/accuracy and throughput validation pending |

The adaptive proposal allocator is a greedy prefix search, not a global optimum or a guarantee of fairness. It uses the existing acceptance estimates and independent child hold costs; it does not alter target sampling, acceptance or commit/rollback. It is enabled only for hybrid lanes with valid price data, positive shared prices and no explicit shared-confidence policy. Missing or unsupported metadata falls back to upstream allocation. The original verifier can trim proposed rows. All choices remain subject to exactness tests. Online learning uses TensorFold's existing row residual machinery; it is not an independently learned per-context target kernel model.

### First hardware gate

Use a separate worktree. Do not interrupt a running stable benchmark. The script's default `--plan` mode never starts or stops a container. Run the new profile only after manually stopping the old service.

```bash
git fetch origin
git worktree add --track -b unbound-perf ../Inkling-2-Mini-Perf origin/unbound-perf
cd ../Inkling-2-Mini-Perf
bash tests/config-test.sh
bash scripts/test-engine.sh
# Optional when the pinned Zig compiler is installed:
bash scripts/test-engine.sh --host-tests

scripts/perf-run.sh baseline --plan
# After the old benchmark completes, stop the qualified service from its own worktree.
scripts/perf-run.sh baseline --execute
```

The script pins the tested checkpoint and uses offline fetch mode, port 8889 on loopback, `inkling2-mini-perf` and `tensorfold-inkling2-perf:c4-dc2ca8a-p72-v3` (p51/p70/p71 remain separately tagged). It refuses execution if the default qualified container is running. It does not stop the qualified container or overwrite its tag. Shared weights are reused read-only. If your cached checkpoint or DFlash2 is missing, prepare it explicitly. Existing explicit .env overrides can still affect non-profile settings; use a fresh worktree and inspect the recorded profile. For authenticated endpoints export API_KEY for benchmark clients. The raw logs remain local; do not publish them if they contain request information.

Run quick correctness checks against the isolated endpoint before treating any profile's timing as valid:

```bash
API_URL=http://127.0.0.1:8889 python3 tools/validate.py \
  --container-name inkling2-mini-perf --profile quick --output validation/perf/quick-baseline.json
```

The validator and benchmark are separate; a benchmark exit code alone is not qualification. Run the full 16-check qualification on the winning profile, and keep its exact image, revision and report.

### A/B sequencing

Use one factor per run. The profiles `baseline`, `shared-costs`, `learn`, `adaptive`, `adaptive-learn`, `lru`, `adaptive-lru`, `depth-3`, `depth-5`, `dflash2`, `dspark`, `route-4k` and `route-8k` are available. Repeat in A-B-B-A order; the profile runner restarts only its own container each time. Default workload is 1/4/8 lanes, 0/12K padded prompts, two repetitions, 8192 total tokens and 1024 reasoning cap. Override via PERF_STREAMS, PERF_PADS, PERF_REPS, PERF_TOKENS, PERF_BUDGET. Replay prompts preserve seeds and the prompt prefix, but measure cache ratios and compare prompt hashes before attributing differences to a setting.

```bash
scripts/perf-run.sh shared-costs --execute
scripts/perf-run.sh adaptive --execute
scripts/perf-run.sh adaptive --execute
scripts/perf-run.sh shared-costs --execute

python3 tools/perf_report.py /path/to/baseline.json /path/to/candidate.json \
  --json-out validation/perf/comparison.json
```

The report distinguishes aggregate wall throughput from server-reported lane decode TPS. It only marks matched cells comparable when prompt hashes, lengths, workload settings, cache ratios and metric coverage match. Older reports lacking prompt hashes remain descriptive. A candidate must also retain completion, cap compliance, exactness and correctness. For a real optimization, target median and slowest/p10 lane speed, not acceptance alone.

### Calibration and P2 profiling

```bash
scripts/perf-run.sh trace --execute
python3 tools/perf_calibrate.py validation/perf/TRACE.log \
  --json-out validation/perf/calibration.json --env-out validation/perf/calibration.env
# Review candidate curves; do NOT automatically source or overwrite .env.
# Apply explicitly exported measured values only to a new adaptive experiment.
scripts/perf-run.sh kprof --execute
python3 tools/perf_kernels.py validation/perf/KPROF.log \
  --json-out validation/perf/kernels.json
```

Trace mode synchronizes both child hold calls and emits their actual depth, group size, position range and wall ms. It is diagnostic only: it changes timing. Verification timing is the existing verify trace. The fitter drops initial samples per bucket, retains median/p95 and requires coverage; measured verify widths override only those table entries, while a supplied hold curve is used as that child's entire candidate table. Never apply a sparse curve blindly. Review its context/stream coverage and compare against the built-in curve. Actual synchronized timings and per-depth acceptance guide next kernel work. Kprof disables graph capture and inserts events, so its timings are only hotspot evidence, not serving benchmarks. New kernel fusions must demonstrate correctness, preserved rounding and improved lane TPS; profiles `kernel-unfused`, `kernel-pdl`, `kernel-generic` use existing kernels to isolate contributions. The generic profile may rebuild the experimental image.

### FP8 paging feasibility and remaining engineering

```bash
python3 tools/perf_kv_geometry.py --positions 4096,32768,131072,278528 \
  --json-out validation/perf/kv-geometry.json
scripts/perf-run.sh bf16-fixed --execute
scripts/perf-run.sh fp8-fixed --execute
scripts/perf-run.sh bf16-shared-32k --execute
```

Existing fixed FP8 uses 128 e4m3 bytes plus a separate 4-byte scale per head/position; BF16 uses 256 bytes. With 2 MiB pages, BF16 code planes map 8192 positions/page, FP8 codes 16384, and fp32 scale planes 524288. Paging every scale plane independently can be wasteful for short contexts. The geometry tool models separate-page scales versus a dense-scale lower-bound alternative for the target's 128 global K/V planes. It excludes sliding/DSpark rings, ledger scratch, zero pages, physical COW and snapshot overhead; it is not an admission estimate. FP8 shared support is experimental and requires `TF_INKLING2_PERF_FP8_PAGES=1` in addition to `KV_DTYPE=fp8 SHARED_KV=1`. 0047 implements code-plane stride/alignment, paired snapshot code ownership plus dense scale copies and fixed scale accounting. Compact shared scale ownership remains future work. Verify code-page COW and scale restoration before relying on it. Validate page-boundary writes, snapshot sharing/reuse and eviction, long-context retrieval, exactness relative to fixed FP8 (not BF16), and memory admission under mixed requests. P2 kernel candidates will be selected using measured hotspot shares rather than adding speculative fusions before hardware profiling.

## Unbound-next branch (qualified baseline)

### Qualified release baseline — 2026-11-28

Live DGX Spark qualification on source commit `4312b5d4ba251c4063fcd53ca4d846ef9dba2148`:
- TensorFold `dc2ca8a1785df6ee5c8489ee7cd18e29cf7b4568`, 41 patches; image recipe hash `cfc4ee2d75c5`, qualification-tool hash `57c32f9ace0e2ddc`.
- Unbound revision `14d5c3e1ced6140d2f150feb74e4c60f65be7bf5`, pinned DFlash2 `4f9088ea66c21f2b99ed657d1941c306b03e84d2`.
- Qualification schema 2: 16/16 checks; 60/60 text completions in the cold matrix, 16/16 in mixed stress; zero truncations, missing reasoning usage, or cap violations in those 76 requests. 36/36 small reasoning tasks and 12/12 isolated code checks passed.
- Baseline: hybrid drafter, BF16 shared KV, 256K logical context, eight slots, 20 GiB prompt-cache budget, 12 GiB memory reserve, 1024-token default reasoning cap, 16384 output ceiling, 0.20 effort, temperature 0.6, top-p 1, top-k 0, FP8 attention/TC prefill enabled, shared draft costs off.
- Cold matrix used 8192 output tokens, 1024 reasoning cap, two repetitions. Numbers below include prefill and scheduling for aggregate wall TPS; lane TPS is server-reported median decode rate, not aggregate divided by slots.

| Prompt padding | Slots | Aggregate wall TPS | Median lane decode TPS | Draft acceptance |
|---:|---:|---:|---:|---:|
| 0 | 1 | 96.21 | 96.59 | 59.94% |
| 0 | 2 | 118.30 | 63.16 | 51.87% |
| 0 | 4 | 169.15 | 46.53 | 54.10% |
| 0 | 8 | 241.33 | 35.12 | 55.57% |
| 12000 | 1 | 67.50 | 70.66 | 57.02% |
| 12000 | 2 | 94.00 | 51.39 | 47.70% |
| 12000 | 4 | 124.10 | 35.52 | 45.68% |
| 12000 | 8 | 160.93 | 24.38 | 44.90% |

These are operator-reported results, not bundled raw reports or CI certification. Preserve the local `validation/full-v2.json` and its checksum. The tests do not prove correctness on arbitrary workloads; eight simultaneous fully populated 256K windows are not guaranteed. Vision data URLs passed; disable remote URL fetching and set API authentication when exposing to other hosts. Remote image fetching was enabled on the tested deployment, but is not necessary for the qualified data-URL tests.

Use the hybrid example as a starting point for a reproducible deployment (do not overwrite an existing .env). Pin the tested model revision and set `MODEL_FETCH=0` for offline use of the verified cached snapshot; use `MODEL_FETCH=1` for fetching the pinned revision. Following `main` is an explicit opt-in to unqualified checkpoint updates. Keep the qualified image under a separate tag before experimenting. This branch intentionally retains the validated engine and scheduling defaults. Performance development belongs in `unbound-perf`; do not promote it until the exactness and full qualification suite pass on the intended profile.


This fork follows [nokeepai/Inkling-2-Mini-Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound)'s current `main` revision rather than hard-coding a release. It expects the native single-shard ModelOpt NVFP4 checkpoint, not GGUF or an adapter. TensorFold and DFlash2 remain independently pinned. This branch adds upstream [PR #2](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold/pull/2), head `b884a25437a652f087acc29428ed1550f0fd394c`, to patches 0001–0030, plus this fork's experimental 0041 reasoning-budget patch. The upstream PR is experimental; its reported GPU tests used the official checkpoint, not Unbound.

```bash
git clone --branch unbound-next https://github.com/Actu4l-Human/Inkling-2-Mini-DGX-Spark-TensorFold.git
cd Inkling-2-Mini-DGX-Spark-TensorFold
cp -n .env.example .env
chmod 600 .env
./start.sh
```

The example selects Unbound with 8 concurrent slots, 262,144 context tokens per slot, DFlash2, native vision, FP8 KV, low reasoning effort, and local-only listening. No model weights are included.

| `MODEL_VARIANT` | Checkpoint | Download |
| --- | --- | --- |
| `stock` | Original Thinking Machines Inkling-2-Mini | Automatic, original pin |
| `derisked` | Local Blackfrost Inkling-2-Mini-Derisked | Manual |
| `unbound` | nokeepai Inkling-2-Mini-Unbound | Automatic, latest Hub main by default |

### PR #2 experimental inference profiles

The original example (`.env.example`) keeps DFlash2 and FP8 KV as its default. The new `.env.hybrid.example` opts into hybrid drafting and shared BF16 KV. Back up your existing .env before replacing it, and retain any site-specific port or bind address.

```bash
cp -p .env ".env.bak.$(date +%Y%m%d-%H%M%S)"
cp .env.hybrid.example .env
chmod 600 .env
bash tests/config-test.sh
DRY_RUN=1 ./start.sh restart
./start.sh restart
```

Or use the optional settings for a single launch, without replacing your current .env:

```bash
KV_DTYPE=bf16 SHARED_KV=1 DRAFTER=hybrid PROMPT_CACHE_GIB=20 ./start.sh restart
```

| Patch | Feature |
| --- | --- |
| 0031 | Host test fixture repair |
| 0032 | Per-depth speculative offered/accepted counts and Prometheus metrics |
| 0033 | Chat/completions logprobs and top_logprobs on request |
| 0034 | DSpark decode kernels |
| 0035 | Optional short-prompt scheduling knobs |
| 0036 | DSpark warm resume and released-context stash |
| 0037 | Shared BF16 KV paging and page-sharing prompt cache |
| 0038 | Paged DSpark global ring |
| 0039 | DFlash2 warm ring reuse |
| 0040 | Hybrid DFlash2/DSpark routing |

`SHARED_KV=1` requires `KV_DTYPE=bf16`. Eight 256K logical windows are overcommitted: requests may wait for pages under memory pressure. Hybrid defaults to DFlash2 below 2,048 prompt tokens, DSpark at or above; cache-aware follow-up routing can preserve DFlash2 below 4,096. Warm drafting is enabled by default. Both drafters load; hybrid uses additional memory and may be slower on some workloads. `PROMPT_CACHE_GIB` maps to `--prompt-cache-gib` (unset: engine default). The profile keeps lossy FP8 attention/prefill optimizations enabled; for the PR's exact-compute mode, set `TF_INKLING2_ATTN_FP8=0 TF_INKLING2_PREFILL_TC=0 TF_INKLING2_ATTN_FP8_TC=0` with BF16 KV.

This branch uses its own default image tag `tensorfold-inkling2-next:${TF_TAG}` to avoid replacing the stable branch's image. The checkpoint cache is shared, and the original container name remains unchanged, so use one branch at a time per Spark unless explicitly configuring separate names, ports and state directories. Switching back to `unbound` may rebuild/check the stable image and will require the non-hybrid FP8 configuration.

For initial A/B tests, use the unchanged DFlash2/FP8 profile on both branches, then test hybrid and shared KV separately. Compare task success, wall-clock time, speculative acceptance, TTFT, tool calls and memory pressure. The PR reports default decode parity with 0001–0030, not a universal speedup. The added engine patches have now been built and validated on a Spark using the pinned Unbound revision below. This is a qualification of that particular configuration, not all checkpoints or profiles.

```bash
curl -s http://127.0.0.1:8888/metrics | grep -E 'spec_decode_num_(offered|accepted)_tokens_per_pos_total'
API_URL=http://127.0.0.1:8888 python3 tools/exact.py
API_URL=http://127.0.0.1:8888 python3 tools/prompt_reuse.py 12000 3 --other
```


### Agent profile, patch 0041 and validation

This fork adds an experimental Inkling-specific reasoning cap: count tokens within the model's `<|content_thinking|>` block(s) and force `<|end_message|>` at the cap. The existing lanes' verified-token cut and rollback machinery is reused. Unlike the generic `</think>` path, the answer/tool framing remains model-generated. The capability report disables generic loop guards and separate answer quotas for Inkling; they are not claimed supported. The original 40 engine patches are unchanged. **Patch 0041 has passed live short, padded, streamed, non-drafted and concurrent cap tests on the fork's tested Unbound revision; validate each new checkpoint/configuration before relying on it.** The hybrid example now sets `THINKING_BUDGET=1024`; the general example retains the uncapped default. Zero explicitly disables the cap. Explicit requests can set positive caps or zero to disable a server default. Numeric CLI efforts follow the numeric API range 0..0.99. The hybrid sample uses `REASONING_EFFORT=0.20`.

```bash
# Update an existing checkout; preserve local .env and any local benchmark scripts before pulling.
git fetch origin
git switch unbound-next
git pull --ff-only
bash tests/config-test.sh
bash scripts/test-engine.sh                   # applies all 41 patches to the pinned source
# bash scripts/test-engine.sh --host-tests    # also runs Zig host tests (requires pinned Zig)
MODEL_FETCH=0 REASONING_EFFORT=0.2 THINKING_BUDGET=0 VALIDATE_ON_START=0 ./start.sh restart
# Verify the budget behavior with the new engine (short and padded DSpark paths in the suite).
API_URL=http://127.0.0.1:8888 python3 tools/agent_checks.py budget
# Only after validation passes:
MODEL_FETCH=0 REASONING_EFFORT=0.2 THINKING_BUDGET=1024 ./start.sh restart
```

`RECLAIM_CHECKPOINT_CACHE=1` (default) asks Linux to evict clean file-cache pages for only the model and drafter weights. The updater also advises files it hashes/copies/downloads. New weight files are flushed before advice; no sudo or global `drop_caches` is used. The kernel may retain pages, so reclamation is not guaranteed. `CUDA_PREFLIGHT=1` prints a CUDA-driver free-memory reading before loading; the existing host floor and native CUDA ledger remain authoritative. Disable either diagnostic independently with 0. Keep the 12 GiB reserve and verified snapshot rollback. No security claims are made for the model or the cache.

```bash
# Self-contained benchmark, supports existing PAD/TOKENS/EFFORT/THINK_BUDGET environment variables.
python3 tools/bench_agents.py --pad 0,12000 --streams 1,2,4,8 --reps 2 --tokens 8192 --thinking-budget 1024 --effort 0.2 --cache-mode cold --json-out validation/agents.json
# The old bench_streams.py entry point is repaired; --sizes now means approximate prompt tokens.
python3 tools/bench_streams.py http://127.0.0.1:8888 --decode-only --streams 1,2,4,8
python3 tools/needle.py needle 200000 --max-tokens 1024
python3 tools/reasoning_sweep.py --efforts .2,.4,.54,.6 --seeds 1234,4321,2026 --json-out validation/reasoning.json
python3 tools/agent_checks.py all
```

Benchmarks measure end-to-end wall throughput including reasoning, prefill and scheduling, plus per-request reported decode rates, TTFT, visible answers and finish reasons. A length-truncated or reasoning-only reply is not proof of task success. Needle tests retain the original deterministic filler and now report the answer, finish reason, reasoning tokens and whether retrieval occurred only in reasoning.

For **code correctness** the harness requests small deterministic Python functions and compares outputs with fixed test cases. Candidate code executes only inside an explicitly available disposable local Docker image, with no network, no host mounts or credentials, non-root user, read-only rootfs, dropped capabilities, resource/output limits and timeout. Docker is not a VM security boundary. Prefer a dedicated disposable VM/rootless runtime for truly hostile generated code; the checks are not adversarially tamper-proof. The harness never executes model-requested tools; vision tests use generated PNG data URLs and tool tests use inert synthetic results. Explicitly pull the test image when you intend to enable code checks:

```bash
docker pull python:3.12-alpine
python3 tools/codecheck.py --efforts .2,.4 --seeds 1234,4321 --json-out validation/code.json
python3 tools/validate.py --profile quick --output validation/quick.json
python3 tools/validate.py --profile full --baseline validation/quick.json --output validation/full.json
```


#### Qualification v2 (unchanged 41-patch engine)

Full qualification now uses a **1,024-token reasoning cap, 8,192 total generated tokens, effort 0.2**, 1/2/4/8 streams, 0/12K padded prompts and two repetitions (60 measured requests in cold mode). A visible answer that ends at the length limit is not a normal completion. Every repetition must meet both the visible-answer and normal-text-completion thresholds (100% by default); every capped request must include valid reasoning usage and respect its own cap. These gates do not prove the generated code is correct; the separate isolated code tests remain required. Performance floors and ceilings are optional, not derived from a single historical timing. Mixed-agent qualification adds two batches of eight requests with 0/3K/12K/24K contexts and 128/512/1024/2048 reasoning budgets, independent synthetic retrieval answers, and at least one request observed at its cap.

```bash
# Existing healthy local server: no engine rebuild or restart needed.
docker pull python:3.12-alpine
python3 tools/validate.py --list-checks
python3 tools/validate.py --profile full --output validation/full-v2.json

# Continue an interrupted report, or retry every nonpassing / missing check.
python3 tools/validate.py --resume --output validation/full-v2.json
python3 tools/validate.py --resume --retry-failed --output validation/full-v2.json

# Rerun just the matrix without discarding other test results.
python3 tools/validate.py --resume --only agent_throughput --output validation/full-v2.json

# New targeted report. --only infers full for a full-only check.
python3 tools/validate.py --only agent_throughput --output validation/agents-v2.json
python3 tools/validate.py --only mixed_agents --output validation/mixed-v2.json
```

Every invocation runs a live health check. A targeted command exits successfully when its selected checks pass, but the report is PARTIAL unless every required profile check has passed. Resume is limited to the same running container/session, revision, engine image, tool hash and exact validation plan, including thresholds and the sandbox image ID. Changed criteria or a restarted container require a fresh report. Old schema-1 reports are comparison baselines only; they cannot certify v2's stricter gates. `--overwrite` archives an existing report rather than silently replacing it. Failed checks and earlier attempts remain in the report history. Reports are saved atomically after each check with an exclusive report lock. An interrupted or missing check cannot certify the profile. Resume operates at the check boundary, not the middle of an inference request or benchmark cell; interruption may wait for in-flight HTTP requests.

Local provenance is discovered from the running host-network Docker container when validating a loopback URL on the Spark. For a different container name, use `--container-name`. Remote endpoints can create unverified reports; remote resume requires operator-supplied `--deployment-id`, `--revision`, `--patch-hash`, and `--image-id` matching the original report. Those remote labels are attestations, not independent proof of the deployed artifact. Do not put credentials in the URL; use `API_KEY`.

#### Cold and warm benchmarks

```bash
# Paired comparison: same prompt and sampling seed, cold request then warm replay.
python3 tools/bench_agents.py --pad 12000 --streams 4 --reps 2 --cache-mode both \
  --tokens 8192 --thinking-budget 1024 --json-out validation/cold-warm.json
# Warm-only: prime each exact prompt with a separate short generation.
python3 tools/bench_agents.py --pad 12000 --streams 4 --cache-mode warm --json-out validation/warm.json
# Mixed-context / mixed-budget stress.
python3 tools/stress_agents.py --json-out validation/mixed-stress.json
```

Fresh prompt prefixes contain a random run nonce before filler, so previous long prompt states cannot accidentally make a new cold measurement warm. Seed and nonce are recorded. Paired runs reuse the exact prompt; priming cost is recorded separately, not counted in measured throughput. There is no global cache flush. The actual cached-token ratio is reported per request and batch. Full qualification defaults to cold mode, with a maximum 10% cached ratio on padded requests of at least 2,048 tokens; warm qualification requires at least 90% reuse for each such request. Short prompts share a substantial template prefix, so their ratios are reported without a cache classification gate. `--cache-mode both` doubles measured matrix work. `replay` is a standalone diagnostic that retains the previous deterministic prefix; it is not a qualification cache mode.

#### Configurable qualification criteria

CLI flags take precedence over `VALIDATION_*` environment values and then defaults. Resume takes the original saved plan unless an explicitly supplied value is identical. Set `VALIDATION_*` in .env for automatic startup validation; ordinary manual Python commands read exported environment variables, not .env. See `python3 tools/validate.py --help` and the environment examples for the full list.

| Flag | Default | Meaning |
|---|---:|---|
| `--tokens` | 8192 | Total generated tokens per agent benchmark request |
| `--thinking-budget` | 1024 | Positive hard cap; zero is not a qualification setting |
| `--effort` | 0.2 | Benchmark reasoning effort |
| `--streams`, `--pads`, `--reps`, `--seed` | 1,2,4,8 / 0,12000 / 2 / 1234 | Matrix shape and sampling seed |
| `--cache-mode` | cold | cold, warm, both |
| `--min-visible`, `--min-completed` | 1.0 / 1.0 | Per-repetition minimum fraction |
| `--cold-max-ratio`, `--warm-min-ratio` | 0.10 / 0.90 | Per-request cache thresholds on padded prompts |
| `--cache-min-pad` | 2048 | Apply cache gate at this requested padding or higher |
| `--min-tps` | 0 | Optional per-batch aggregate wall TPS floor |
| `--max-ttft-p95` | 0 | Optional per-batch TTFT p95 ceiling in seconds |
| `--mixed-streams`, `--mixed-pads`, `--mixed-budgets` | 8 / 0,3000,12000,24000 / 128,512,1024,2048 | Mixed-agent coverage |
| `--mixed-efforts`, `--mixed-reps`, `--mixed-tokens` | high,0.2,0.4,0.6 / 2 / 8192 | Mixed-agent workload settings |
| `--min-mixed-accuracy` | 1.0 | Minimum objective retrieval accuracy per mixed batch |

The budget invariant is mandatory even if completion thresholds are deliberately lowered. A custom plan is not equivalent to the default full qualification. Comparison reports only match performance cells when benchmark configuration and criteria match (cache conditions remain measured, not assumed).

```bash
python3 tools/validate.py --profile full --cache-mode both \
  --baseline validation/full-v2.json --output validation/full-paired.json
```

The environment examples opt into `VALIDATE_ON_START=quick` (existing .env defaults to 0). Set to quick or full for an automatic report under `$STATE_DIR/validation/`. A cached whole-profile PASS is reused only for the same revision, image, weight stamp, effective serving configuration, tool source hash and qualification-plan hash. Failed/partial reports from a previous container are archived before new validation; no cross-session evidence is merged. Full validation can be lengthy. Prepare the sandbox image first. `VALIDATION_REQUIRED=1` makes startup return nonzero on a nonpassing report but leaves the server running. No automatic promotion, rollback or external telemetry is implemented.



### Updates and rollback

On each actual start/restart (unless already running and no restart requested), the updater obtains the current commit SHA and file metadata from the Hub. Downloads use that immutable commit, not the moving branch. Runtime files are checked against the published LFS SHA-256 or Git blob ID, then stored in a revision-specific snapshot. Unchanged files are reused; verified older snapshots remain on disk. The existing legacy Unbound V3 download is also considered for reuse if its content matches. The standard preparation script still validates model layout, target/MTP and DFlash2 hashes. A failed sync or unsupported layout does not stop the running container. This is not a hot reload; restart to load an update.

```bash
./start.sh restart                       # check latest, fetch changes and restart
MODEL_FETCH=0 ./start.sh restart         # offline: use last verified snapshot for selected ref
HF_REVISION=<commit-or-tag> ./start.sh restart   # optional rollback/explicit ref
MODEL_VARIANT=unbound ./scripts/fetch.sh        # sync without restarting
```

Unbound's stable API name is `Inkling-2-Mini-Unbound` unless `SERVED_NAME` is explicitly set. Snapshots default to `$HOME/models/hf/Inkling-2-Mini-Unbound/snapshots/<commit>`. Set `UNBOUND_MODEL_ROOT` to move the cache, or `UNBOUND_IMPORT_DIR` to reuse a preexisting download from another directory. Old snapshots are not automatically removed; monitor disk space. Dry-run resolves metadata only (no weight download); `MODEL_FETCH=0` uses cached metadata. Unbound requires network access to Hugging Face for online updates, Python 3 and curl. `HF_TOKEN` is optional for public files.

Without an explicit selector the original default remains stock; the legacy `RERISKED=1` / `DERISKED=1` still select Derisked. Explicit `MODEL_VARIANT` wins.

```bash
MODEL_VARIANT=stock ./start.sh restart
MODEL_VARIANT=derisked ./start.sh restart
MODEL_VARIANT=unbound ./start.sh restart
```

When migrating an existing .env, back it up and remove manually pinned `MODEL_DIR`, `MODEL_LABEL`, `SERVED_NAME`, `HF_REPO`, `HF_REVISION`, `SHARD_SHA256`, `MTP_SHA256` and `MODEL_FETCH` settings unless deliberately overriding. Unbound's expected weight hashes are derived from the selected Hub commit, not local hash overrides. Patch 0041 adds numeric CLI reasoning effort in the range 0..0.99 and retains active named efforts. For agent workloads, start with low/0.2; higher efforts and hard caps require task-specific validation.

**Validation status:** V3 architecture and all three weight hashes passed on a DGX Spark. Newer releases must retain the supported runtime file layout and architecture; passing hashes does not guarantee working inference. Full inference, vision, tool calls, DFlash2 acceptance and concurrent performance must be validated for each release. Published upstream benchmarks below describe stock/Derisked, not Unbound. Keep the endpoint behind trusted network controls and enforce external authorization and least-privilege sandboxing. Model behavior and tool-name filtering are not security boundaries.

```bash
bash tests/config-test.sh                  # CPU-only config and mocked updater tests
DRY_RUN=1 ./start.sh restart               # preview
curl -s http://127.0.0.1:8888/v1/models
API_URL=http://127.0.0.1:8888 python3 tools/exact.py
```

## Quick start

```bash
git clone https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold.git
cd Inkling-2-Mini-DGX-Spark-TensorFold
./start.sh
```

On the first run, `./start.sh` does five things:
1. Downloads `thinkingmachines/Inkling-2-Mini` (~18.8 GB) and `incoai/Inkling-2-Mini-DFlash2` (~1 GB), both resumable.
2. Builds `tensorfold-inkling2:c4-dc2ca8a`, with the kernels embedded in the binary for `sm_121`.
3. Verifies the checkpoint's and the draft model's SHA-256 once.
4. Launches the server on port `8888`.
5. Runs a smoke test.

Override settings with environment variables or a `.env` file next to `start.sh`.

```bash
curl -s http://<spark-address>:8888/v1/models

curl -s http://<spark-address>:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Inkling-2-Mini",
  "messages": [{"role": "user", "content": "Write a Python fibonacci function."}],
  "max_tokens": 2000
}'
```

```bash
./start.sh restart                  # restart (validates args before stopping)
RERISKED=1 ./start.sh restart       # serve the local Inkling-2-Mini-Derisked folder
PARALLEL=4 ./start.sh restart       # fewer streams, more prompt cache
./stop.sh                           # stop the container
docker logs -f inkling2-mini-tf     # follow server logs
curl -s http://<spark-address>:8888/health
```

- `FOREGROUND=1 ./start.sh` stays attached.
- `DRY_RUN=1 ./start.sh` prints the `docker run` command without changing anything.
- Extra arguments pass straight to `tensorfold-native serve` (`./start.sh restart --context 131072`).

## KV cache & memory budget

On a 128 GB DGX Spark with the defaults (`CONTEXT=262144`, `PARALLEL=8`, `KV_DTYPE=fp8`, `DRAFTS=1`, `VISION=1`,
`TENSORFOLD_MEMORY_RESERVE_GIB=9`):

- **Weights:** ~19.9 GiB (`17.60 GiB` target + `1.67 GiB` DFlash2 + `0.59 GiB` vision), plus scratch. DFlash2's share holds its layers as
  FP8 copies, the target head as an NVFP4 copy, the selector's codebooks and its scratch.
- **Active KV slots:** **36.7 GiB** (`4.59 GiB` a stream × 8 streams = **2,097,152 active tokens**). That's the `fp8` target KV plus DFlash2's
  fixed 40 MiB ring a stream: 5 layers' bf16 K/V over its 2,048-position window.
- **Prompt cache pool:** whatever is left after a `9.0 GiB` reserve. That's **18.5 GiB** on an otherwise idle Spark, less when other
  containers share the memory.
- **Engine total:** ~59.8 GiB (`model 59.83 GiB` in the log) plus the prompt cache.
- **`DRAFTER=dspark`:** `1.54 GiB` of drafter weights and `5.56 GiB` a stream, because DSpark's global layer keeps a bf16 K/V row for every
  position in the window. That leaves a 16.0 GiB prompt cache.

Every stream reserves its full `CONTEXT` window at startup. For exact serving:
- `KV_DTYPE=bf16` (with, say, `PARALLEL=4`) for bf16 KV caches;
- `TF_INKLING2_ATTN_FP8=0` for bf16 attention projections;
- `TF_INKLING2_PREFILL_TC=0` for bf16 prefill experts;
- `TF_INKLING2_ATTN_FP8_TC=0` for bf16-activation prompt attention projections.

## Configuration

All defaults live in [`scripts/config.sh`](scripts/config.sh). Override them from the environment (`PARALLEL=4 ./start.sh restart`) or from
`.env` (the environment wins):

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_VARIANT` | unset | `stock`, `derisked`, `unbound` (latest compatible checkpoint); explicit selector overrides legacy flags |
| `HF_REVISION` | `main` (Unbound) | Hub ref to resolve; optionally specify a tag or commit for rollback |
| `MODEL_FETCH` | `1` (stock/Unbound) | Unbound: `1` check Hub and sync; `0` use a verified cached snapshot |
| `UNBOUND_MODEL_ROOT` | `$HOME/models/hf/Inkling-2-Mini-Unbound` | Revision-specific Unbound cache root |
| `RERISKED` | `0` | legacy fallback: `0` selects stock, `1` selects local Derisked when `MODEL_VARIANT` is unset |
| `MODEL_DIR` | `$HOME/models/hf/Inkling-2-Mini` | checkpoint folder, mounted read-only at `/models/ink` |
| `PARALLEL` | `8` | concurrent request slots (each gets a full `CONTEXT` window) |
| `CONTEXT` | `262144` | prompt + reply window a stream (up to `1048576`) |
| `KV_DTYPE` | `fp8` | target KV cache: `fp8` or `bf16` (exact) |
| `DRAFTS` | `1` | `1`: draft with `DRAFTER`; `0`: `--no-drafts` |
| `DRAFTER` | `dflash2` | `dflash2`: the DFlash2 draft model (`--drafter /models/draft`); `dspark`: the checkpoint's DSpark head (`--drafter /models/ink`); `hybrid`: DFlash2 below 2,048 prompt tokens, DSpark from there (`0040`) |
| `PROMPT_CACHE_GIB` | unset | Explicit prompt-cache size in GiB; unset uses engine auto sizing |
| `SHARED_KV` | `0` | `1` (with `KV_DTYPE=bf16`): caches on pages leased per request (`0037`, and DSpark's global ring with `0038`), so `PARALLEL` × `CONTEXT` may exceed memory; pass `--prompt-cache-gib` |
| `0035` | Opt-in prompt scheduling: `TENSORFOLD_PREFILL_SHORT_ROWS` (the short-prompt threshold, default 512 rows) and `TENSORFOLD_PREFILL_SHORT_BURST` (short prompts a visit) |
| `0036` | DSpark keeps a released stream's context, and stashes released contexts (`TF_INKLING2_DRAFT_STASH_MIB`, default 512), so a prompt resumed from the prompt cache drafts warm (`TF_INKLING2_DRAFT_KEEP=0` for the old path, `TF_INKLING2_RESUME_TRACE=1` logs each resume) |
| `0040` | Optional combined drafter (`DRAFTER=hybrid`, i.e. `TF_INKLING2_DSPARK_DIR` with a DFlash2 `--drafter`): DFlash2 for prompts below `TF_INKLING2_DFLASH2_MAX_PROMPT` (2,048) tokens, DSpark from there; a resumed prompt follows the drafter that holds its context; DFlash2's chances apply only to a step whose one stream drafts with DFlash2 (lanes `Facts.chances_lone`); no prompt trim (`0020`), as DSpark reads every prompt row |
| `DRAFTER_DIR` | `$HOME/models/hf/Inkling-2-Mini-DFlash2` | DFlash2 folder (auto-fetched), mounted read-only at `/models/draft` |
| `VISION` | `1` | `1`: Inkling 2 vision tower (`--vision`, ~0.59 GiB, PNG/JPEG/WebP); `0`: text only |
| `VISION_URLS` | `0` | `1`: also fetch http(s) image URLs (`--vision-urls`); `data:` URLs always work |
| `VISION_MAX_IMAGES` / `VISION_IMAGE_TOKENS` | unset | images a request (engine default 4, up to 100) and an image's token budget (default 4,096) |
| `THINKING` / `REASONING_EFFORT` | `1` / unset (`high` for Unbound) | thinking toggle and optional CLI effort (`low`, `medium`, `high`, `xhigh`); chat-template options may differ |
| `TEMPERATURE` / `TOP_P` / `TOP_K` | `1.0` / `1.0` / `0` | default sampling (a request's own values win) |
| `MAX_TOKENS` | `32768` | reply budget when a request sets none |
| `PORT` / `HOST` | `8888` / `0.0.0.0` | API listen address |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `9` | memory kept free when sizing the KV and prompt-cache pool |
| `TF_INKLING2_ATTN_FP8` | `1` | FP8 attention projections (`0` for exact bf16) |
| `TF_INKLING2_PREFILL_TC` | `1` | Blackwell native FP4/MXFP8 prefill tensor cores (`0` for exact bf16 MMA) |
| `TF_INKLING2_ATTN_FP8_TC` | `1` | FP8 tensor-core prompt attention projections (`0` for exact bf16 activations; decode stays bf16) |
| `NATIVE_FP_DECODE` | `1` | build with `-Dnative-fp-decode` (sm_121a's native FP4/FP8 decode in the expert kernels; exact) |

### API notes

- **Endpoints:** `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages` (Messages format), `/v1/models`, `/tokenize`,
  `/detokenize`, `/health`, `/metrics`.
- **Vision:** on by default (`VISION=1`, `--vision`). It takes PNG, JPEG and WebP `image_url` data URLs: 4 images a request by default, up to
  100 with `VISION_MAX_IMAGES`. `VISION_URLS=1` also allows http(s) image URLs. An image that can't be decoded is an HTTP 400.
- **Structured output & tool calling:** `response_format` (`json_schema`, `json_object`), `guided_regex`, `guided_choice`, and `tool_choice`
  (`auto`, `required` or a named function). `TF_TOOL_CALL_GUARD=1` hides well-formed calls to tools the request did not offer, and
  `TF_TOOL_CALL_DEBUG=1` logs rejected envelopes.
- **Dashboard:** pass `--dashboard`. With `TENSORFOLD_API_KEY` set, add `--dashboard-open` so a browser can open `/dashboard` and `/stats`
  without the key.
- **Thinking:** the model reasons before answering even at `reasoning_effort: "none"`, so give replies enough `max_tokens`. Per request,
  `"chat_template_kwargs": {"reasoning_effort": "low"}` adjusts it.
- **Exact serial reference:** `"draft": false` on any request turns drafting off. Drafted replies match `"draft": false` token for token.
- **Admission:** when all `PARALLEL` slots are full, new requests are rejected rather than queued.

## Patches (`patches/0001`–`0040`)

Applied in order onto TensorFold `dc2ca8a1` (PR #4441) by `scripts/prepare.sh`:

| Patches | Summary |
| --- | --- |
| `0001`–`0004` | Drafted verify windows with exact conv rollback and taps; the CUDA DSpark drafter (`mtp.safetensors`); `--kv-cache fp8`; the Inkling 2 reply, reasoning and tool parser (PR #4124) |
| `0005`–`0009` | Kernel speedups, all exact: tiled loop mix, batched DSpark holds, FP8 draft head and layers, a 2-warp NVFP4 expert split, a certified lazy unembedding head, warp top-k, fused sliding prompt attention and multi-row projections |
| `0010`–`0012` | vLLM-compatible `reasoning_effort` and `reasoning` field; bf16 decode attention prefetch (`cp.async`); opt-in FP8 attention projections (`TF_INKLING2_ATTN_FP8=1`) |
| `0013` | Structured output (`response_format`, `guided_*`) and `tool_choice` (`required`, a named function) on CUDA: grammar-masked greedy and sampled draws, vLLM-parity Inkling framing and tool-choice prompts, and `libtfgrammar.so` built from the patched tree with xgrammar v0.2.8's compile cache off |
| `0014` | Exact speedups: 4,096-row prompt passes and a 64-entry CUDA graph cache (`wide_graphs`) for drafted and multi-row verify rounds (`TF_INKLING2_WIDE_GRAPHS=0` for the old path) |
| `0015` | Blackwell native block-scaled tensor-core prefill experts (`sm_121a`, `TF_INKLING2_PREFILL_TC=1`): prompt activations quantized once a layer (38 MiB of scratch), then `kind::mxf4nvf4` (layers 0–19) and `kind::mxf8f6f4` (20–23) run directly over TensorFold's packed weights |
| `0016` | Native CUDA vision encoder (`inkling2_vision`): `Inkling2ImageProcessor` (PNG/JPEG/WebP, EXIF orientation, 8×8 checkerboard alpha, `-1.0` padding to 40×40 tiles), the 23-layer ViT with 2D pairwise axial RoPE, LayerScale and bilinear position embeddings, `vision_kernel<64, 8>` tensor-core attention, the 2×2 spatial merge and GELU projector, and image embeddings spliced into the prompt (`--vision`) |
| `0017` | Server fixes: the reply grammar is freed when a stream fails to start (`lane_stream.zig`); opt-in `TF_TOOL_CALL_GUARD=1` and rejected tool-envelope logs (`TF_TOOL_CALL_DEBUG=1`); `--vision-max-images` up to 100; `--dashboard-open` |
| `0018` | DFlash2 drafter (`mini_dflash.zig`, `inkling2/dflash.cu`): `--drafter` on a DFlash2 folder loads it in place of DSpark. Committed taps go through `fc` and the hidden norm into 5 layers' 2,048-position K/V rings; one pass embeds the pending token and 7 masks and runs the two-tap dynamic convs, non-causal block attention and SwiGLU (layers as FP8 copies); an NVFP4 copy of the target head gives each row's top 16, and a GPU candidate selector walks the path (keyed draws for sampled requests). A stream alone gives the round planner each draft's chance, the selector's probability calibrated by what landed. After TensorFold's GLM-5.3-Flash CUDA DFlash2 and [tonyd2wild](https://github.com/tonyd2wild)'s [Inkling DFlash2 patch](https://github.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark) |
| `0019`–`0028` | Decode and prefill speedups: calibrated 64-row `shared_costs` and DFlash2 `hold_costs`; skip expired DFlash2 prompt ingest and unread last-visit prompt rows; batched DFlash2 ingest, FP8 `fc`/`kv`, graphed holds, shared ring attention and two-pass radix top-16 selector; fused activation quantization in TC MoE up epilogue; opt-in FP8 tensor-core prompt attention projections (`TF_INKLING2_ATTN_FP8_TC=1`); async raw fp8 K/V prompt attention staging with native `e4m3x2` dequant and trimmed global `grid.z`; native `e2m1x2`/`e4m3x2` decode expert unpacking; 128×128 exact FP8 prompt projections; fused decode K/V 4-tap conv + prep |
| `0029`–`0030` | Prefill fusions and wider chunks (after [plotarmordev](https://github.com/plotarmordev)'s PR #6 and PR #7): fuse prompt loop `gate_prep` into `tf_ink2_loop_gate_down_rows`, direct 4/6-plane consumer stores from `tf_ck8_128_row_split` (eliminating `m.s.fused` staging and `tf_ink2_split_cols`), and 8,192-row prompt chunks |
| `0031` | Test fix: `kernels_test.zig` builds the `Kernels` fixture with the fields `0005`, `0011`, `0024` and `0028` added, so `zig build test-inkling2-cuda-host` compiles again |
| `0032` | Per-depth draft counters: each reply's `speculative.offered_by_depth` / `accepted_by_depth` and `/metrics` `tensorfold:spec_decode_num_{offered,accepted}_tokens_per_pos_total{position}` |
| `0033` | OpenAI `logprobs` / `top_logprobs` on `/v1/completions` and chat: the first token's row and every verify row from the forward's FP32 logits (the lazy head is skipped for a logprob round), with `--drafter` too |
| `0034` | DSpark decode kernels, exact: attention keys in up to 32 chunks a call, the vocabulary step finishing each stream on its own lane, a warp a query row |
| `0035` | Opt-in prompt scheduling: `TENSORFOLD_PREFILL_SHORT_ROWS` (the short-prompt threshold, default 512 rows) and `TENSORFOLD_PREFILL_SHORT_BURST` (short prompts a visit) |
| `0036` | DSpark keeps a released stream's context, and stashes released contexts (`TF_INKLING2_DRAFT_STASH_MIB`, default 512), so a prompt resumed from the prompt cache drafts warm (`TF_INKLING2_DRAFT_KEEP=0` for the old path, `TF_INKLING2_RESUME_TRACE=1` logs each resume) |
| `0037` | Shared KV (`TF_INKLING2_SHARED_KV=1`, bf16 KV): the 8 whole-cache visits on 2 MiB VMM pages leased per request from one ledger with the prompt cache, a read-only zero page under unwritten rows, snapshots sharing whole pages; 8 × 262,144 bf16 windows with a 20 GiB prompt cache |
| `0038` | With shared KV, DSpark's global ring on leased pages too (`TF_INKLING2_DRAFT_PAGES=1`), mapped a lease quantum at a time; one drafter stash arena (`mini_stash.zig`) |
| `0039` | DFlash2 keeps a released stream's ring: a prompt resumed from the prompt cache whose new rows do not fill the 2,048-row window attends its kept context instead of drafting cold (`TF_INKLING2_DRAFT_KEEP=0` for the old path) |
| `0040` | Optional combined drafter (`DRAFTER=hybrid`, i.e. `TF_INKLING2_DSPARK_DIR` with a DFlash2 `--drafter`): DFlash2 for prompts below `TF_INKLING2_DFLASH2_MAX_PROMPT` (2,048) tokens, DSpark from there; a resumed prompt follows the drafter that holds its context; DFlash2's chances apply only to a step whose one stream drafts with DFlash2 (lanes `Facts.chances_lone`); no prompt trim (`0020`), as DSpark reads every prompt row |

## Tools

`tools/` talks to the running server (`API_URL`, default `http://127.0.0.1:8888`, or `PORT`):

| Script | What it checks |
| --- | --- |
| `tools/exact.py` | greedy replies: drafted, `"draft": false` and concurrent must match token for token |
| `tools/prompt_reuse.py` | multi-turn prompt cache reuse |
| `tools/needle.py` | passphrase retrieval in a ~200k-token haystack |
| `tools/bench_streams.py` | decode at 1 to N concurrent requests and prefill 4k to 128k |
| `tools/client.py` | CLI chat client and shared helpers |

## Repository layout

```
start.sh      set up (first run) and start the server
stop.sh       stop it
scripts/      config.sh, prepare.sh, fetch.sh, banner.sh
patches/      0001–0040 applied onto TensorFold at TF_REF
tools/        verification scripts
CREDITS.md    upstream credits
NOTICE        third-party notices
```

## License

Apache-2.0, see [`LICENSE`](LICENSE). Model weights are not part of this repository: `thinkingmachines/Inkling-2-Mini` is Apache-2.0 with Thinking
Machines' [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/), and `Inkling-2-Mini-Derisked` is subject to
the upstream terms and notices.

**Third-party software in the image.** The image `scripts/prepare.sh` builds is based on NVIDIA's PyTorch container
(`nvcr.io/nvidia/pytorch:26.07-py3`). The NVIDIA software in it is governed by the
[NVIDIA Software License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/) and the
[Product-Specific Terms for NVIDIA AI Products](https://www.nvidia.com/en-us/agreements/enterprise-software/product-specific-terms-for-ai-products/).
By running the image you accept them. The Apache-2.0 license covers this repository's scripts and patches only. The image also carries the licenses of xgrammar,
libjpeg-turbo and libwebp, which it builds.

## Credits

- **Recipe & patches (`0001`–`0003`, `0005`–`0028`):** created and built by **[MiaAI-Lab](https://github.com/MiaAI-Lab)** (Mia's AI Lab). That
  includes:
  - CUDA DSpark and DFlash2 drafting, `--kv-cache fp8`, and decode and prefill kernel optimizations;
  - 4,096-row passes, wide verify CUDA graphs, and Blackwell native FP4/MXFP8 prefill tensor cores;
  - structured output and `tool_choice`, and native CUDA `inkling2_vision` image support;
  - full TensorFold serving support for `Inkling-2-Mini-Derisked`, whose upstream
    [deployment kit](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked/blob/main/deployment-kit/AGENT_INSTRUCTIONS.md) only targets
    vLLM.

  Benchmarked with [sparkDash](https://github.com/MiaAI-Lab/sparkDash/).
- **Engine:** [TensorFold](https://github.com/ashhart/TensorFold) and `tensorfold-native` by Ash Hart ([ashhart](https://github.com/ashhart))
  and contributors.
- **Inkling 2 Mini on CUDA:**
  - Jürgen Schmied ([jschmied](https://github.com/jschmied), [PR #4441](https://github.com/ashhart/TensorFold/pull/4441),
    [#4640](https://github.com/ashhart/TensorFold/pull/4640));
  - [ajensenwaud](https://github.com/ajensenwaud): the Inkling 2 kernels and the reply parser, patch `0004` (#4124–#4128);
  - [BlivionIaG](https://github.com/BlivionIaG), [sethforprivacy](https://github.com/sethforprivacy), [gilby](https://github.com/gilby) and
    [akol1](https://github.com/akol1).
- **Blackwell prefill & chunking ideas:** [Basalt](https://github.com/jesdga95/basalt) by [jesdga95](https://github.com/jesdga95).
- **Reply-grammar leak fix (`0017`):** SvangenStudios' PR #28.
- **DFlash2 drafter (`0018`):** [tonyd2wild](https://github.com/tonyd2wild)'s independent Inkling 2 Mini DFlash2 patch
  ([Inkling-2-Mini-NVFP4-DGX-Spark](https://github.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark), Apache-2.0): the NVFP4 draft-head copy and
  the lone-stream draft chances calibrated by what landed.
- **Prefill loop gate fusion, direct plane stores & 8,192-row chunks (`0029`–`0030`):** [plotarmordev](https://github.com/plotarmordev) (PR #6 and PR #7).
- **Model & derivative:** [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines;
  `Inkling-2-Mini-Derisked` by Blackfrost.
- **Runtime dependencies:** [xgrammar](https://github.com/mlc-ai/xgrammar) (`libtfgrammar.so`, Apache-2.0),
  [libjpeg-turbo](https://libjpeg-turbo.org) and [libwebp](https://chromium.googlesource.com/webm/libwebp) (BSD-3-Clause),
  [Zig](https://ziglang.org), and NVIDIA CUDA.

Full list in [`CREDITS.md`](CREDITS.md).
