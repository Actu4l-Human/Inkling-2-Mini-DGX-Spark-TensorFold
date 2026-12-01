# Shared, fail-closed v3 controls. Source after server variables or before runner profile selection.
V3_FLAGS=(
  TF_INKLING2_DFLASH2_VCAP
  TF_INKLING2_DFLASH2_HOTVOCAB
  TF_INKLING2_DFLASH2_BV
  TF_INKLING2_DFLASH2_BV_FULL
  TF_INKLING2_DFLASH2_BV_STATS
  TF_INKLING2_PROMPT_ATTN_V2
  TF_INKLING2_PREFILL_GLUE_V2
  TF_INKLING2_PROMPT_ATTN_FA2
  TF_INKLING2_LOOP_TC
  TF_INKLING2_ROWS_TC
  TF_INKLING2_SAMPLED_TAIL_V2
  TF_INKLING2_FA2_KV8_EXPAND
  TF_INKLING2_QKV3
  TF_INKLING2_HEAD_BF16X
  TF_INKLING2_HEAD_BF16X_CHECK
  TF_INKLING2_PROMPT_MOE_V2
  TF_INKLING2_PROMPT_MOE_V2_MODE
  TF_INKLING2_DFLASH2_PRICING_V2
  TF_INKLING2_LOOP_TC_R1
  TF_INKLING2_PROMPT_MOE_V3
  TF_INKLING2_GLUE_CHECK
  TF_QMMF_BN64_NAT_E4M3
  TF_CK8_3STAGE
  TF_INKLING2_PERF_COMPACT_SCALES
  TF_INKLING2_PERF_SCALE_TRACE
  TF_INKLING2_PERF_HYBRID_BV_SHADOW
  TF_INKLING2_PERF_DSPARK_HEAD_COMPACT
  TF_INKLING2_PERF_DSPARK_SKIP_INACTIVE
  TF_INKLING2_PERF_DSPARK_ABSORB_BATCH
)
v3_defaults() {
  local key value
  for key in "${V3_FLAGS[@]}"; do
    value="${!key:-0}"
    [[ "$value" =~ ^[01]$ ]] || { echo "$key must be 0 or 1" >&2; return 1; }
    export "$key=$value"
  done
  export TF_INKLING2_PERF_MOE_V3_MIN_POS="${TF_INKLING2_PERF_MOE_V3_MIN_POS:-0}"
  export TF_INKLING2_PERF_VERIFY_MOE_V3_MIN_ROWS="${TF_INKLING2_PERF_VERIFY_MOE_V3_MIN_ROWS:-0}"
  export TF_INKLING2_PERF_VERIFY_MOE_V3_CTAS="${TF_INKLING2_PERF_VERIFY_MOE_V3_CTAS:-0}"
}
v3_reset() {
  local key
  for key in "${V3_FLAGS[@]}"; do export "$key=0"; done
  export TF_INKLING2_PERF_MOE_V3_MIN_POS=0
  export TF_INKLING2_PERF_VERIFY_MOE_V3_MIN_ROWS=0 TF_INKLING2_PERF_VERIFY_MOE_V3_CTAS=0
}
v3_enable_prefill() {
  export TF_INKLING2_PROMPT_ATTN_V2=1
  export TF_INKLING2_PREFILL_GLUE_V2=1
  export TF_INKLING2_PROMPT_ATTN_FA2=1
  export TF_INKLING2_LOOP_TC=1
  export TF_INKLING2_ROWS_TC=1
  export TF_INKLING2_PROMPT_MOE_V2=1
  export TF_CK8_3STAGE=1
  export TF_INKLING2_LOOP_TC_R1=1
  export TF_INKLING2_PROMPT_MOE_V3=1
}
v3_enable_decode() {
  export TF_INKLING2_SAMPLED_TAIL_V2=1
  export TF_INKLING2_QKV3=1
  export TF_QMMF_BN64_NAT_E4M3=1
}
v3_validate() {
  # BV's stopping rule and new DFlash2 hold prices have not been qualified
  # with hybrid's per-child adaptive allocation. Do not silently combine them.
  if [[ "$TF_INKLING2_DFLASH2_VCAP" == 1 || "$TF_INKLING2_DFLASH2_BV" == 1 || "$TF_INKLING2_DFLASH2_BV_FULL" == 1 || ( "$TF_INKLING2_DFLASH2_BV_STATS" == 1 && "$TF_INKLING2_PERF_HYBRID_BV_SHADOW" != 1 ) || "$TF_INKLING2_DFLASH2_PRICING_V2" == 1 ]]; then
    [[ "$DRAFTER" == dflash2 && "$DRAFTS" == 1 && "${TF_INKLING2_PERF_ADAPTIVE:-0}" == 0 ]] || { echo "v3 VCAP/BV/retimed pricing require standalone DFlash2 (no hybrid adaptive)" >&2; return 1; }
  fi
  if [[ "$TF_INKLING2_DFLASH2_BV" == 1 ]]; then
    [[ "$TF_INKLING2_DFLASH2_VCAP" == 1 ]] || { echo "v3 BV requires VCAP stopping-rule allocation" >&2; return 1; }
  fi
  if [[ "$TF_INKLING2_DFLASH2_BV_FULL" == 1 ]]; then
    [[ "$TF_INKLING2_DFLASH2_BV" == 1 && "$TF_INKLING2_SAMPLED_TAIL_V2" == 1 ]] || { echo "v3 full BV requires BV and sampled tail v2" >&2; return 1; }
  fi
  if [[ "$TF_INKLING2_FA2_KV8_EXPAND" == 1 ]]; then
    [[ "$KV_DTYPE" == fp8 && "$SHARED_KV" == 0 && "$TF_INKLING2_PROMPT_ATTN_FA2" == 1 ]] || { echo "v3 FP8 expansion requires fixed FP8 KV and FA2; shared pages not qualified" >&2; return 1; }
  fi
  if [[ "$TF_INKLING2_PROMPT_ATTN_FA2" == 1 && "$TF_INKLING2_PROMPT_ATTN_V2" != 1 ]]; then
    echo "v3 FA2 requires prompt attention v2" >&2; return 1
  fi
  if [[ "$TF_INKLING2_LOOP_TC" == 1 && "$TF_INKLING2_PREFILL_GLUE_V2" != 1 ]]; then
    echo "v3 loop TC requires glue v2" >&2; return 1
  fi
  if [[ "$TF_INKLING2_LOOP_TC_R1" == 1 && "$TF_INKLING2_LOOP_TC" != 1 ]]; then
    echo "v3 loop R1 requires loop TC" >&2; return 1
  fi
  if [[ "$TF_INKLING2_PROMPT_MOE_V3" == 1 && "$TF_INKLING2_PROMPT_MOE_V2" != 1 ]]; then
    echo "v3 prompt MoE requires v2 rank-ordered tiles" >&2; return 1
  fi
  if [[ "$TF_QMMF_BN64_NAT_E4M3" == 1 && "$NATIVE_FP_DECODE" != 1 ]]; then
    echo "v3 native FP8 projections require NATIVE_FP_DECODE=1" >&2; return 1
  fi
  if [[ "$TF_INKLING2_HEAD_BF16X_CHECK" == 1 && "$TF_INKLING2_HEAD_BF16X" != 1 ]]; then
    echo "v3 bf16x check requires bf16x head" >&2; return 1
  fi
  if [[ "$TF_INKLING2_PERF_COMPACT_SCALES" == 1 ]]; then
    [[ "$KV_DTYPE" == fp8 && "$SHARED_KV" == 1 && "${TF_INKLING2_PERF_FP8_PAGES:-0}" == 1 ]] || { echo "compact scales require shared FP8 code pages" >&2; return 1; }
  fi
  if [[ "$TF_INKLING2_PERF_SCALE_TRACE" == 1 && "$TF_INKLING2_PERF_COMPACT_SCALES" != 1 ]]; then
    echo "scale trace requires compact scales" >&2; return 1
  fi
  if [[ "$TF_INKLING2_PERF_HYBRID_BV_SHADOW" == 1 ]]; then
    [[ "$DRAFTER" == hybrid && "$DRAFTS" == 1 &&
       "$TF_INKLING2_DFLASH2_BV_STATS" == 1 && "$TF_INKLING2_DFLASH2_BV" == 0 &&
       "$TF_INKLING2_DFLASH2_BV_FULL" == 0 && "$TF_INKLING2_DFLASH2_VCAP" == 0 &&
       "$TF_INKLING2_DFLASH2_PRICING_V2" == 0 && "${TF_INKLING2_PERF_ADAPTIVE:-0}" == 0 &&
       "${TF_INKLING2_COPY_DRAFTS:-0}" == 0 && "${TF_INKLING2_DRAFT_KEYED:-1}" == 1 &&
       "$TOP_K" =~ ^([1-9]|[1-5][0-9]|6[0-4])$ ]] || {
      echo "hybrid BV shadow needs keyed hybrid drafts, sparse top-k 1..64, stats only, no VCAP/adaptive/copy drafts" >&2; return 1; }
  fi
  if [[ ! "$TF_INKLING2_PERF_MOE_V3_MIN_POS" =~ ^(0|[1-9][0-9]{0,6})$ ]]; then
    echo "MoE V3 context threshold must be an integer 0..9999999" >&2; return 1
  fi
  if [[ "$TF_INKLING2_PERF_MOE_V3_MIN_POS" != 0 ]]; then
    [[ "$TF_INKLING2_PROMPT_MOE_V2" == 1 && "$TF_INKLING2_PROMPT_MOE_V3" == 1 && "$TF_INKLING2_PROMPT_MOE_V2_MODE" == 0 ]] || { echo "contextual MoE V3 requires the 128-pair v2/v3 form" >&2; return 1; }
  fi
  if [[ "$TF_INKLING2_PERF_DSPARK_HEAD_COMPACT" == 1 || "$TF_INKLING2_PERF_DSPARK_SKIP_INACTIVE" == 1 || "$TF_INKLING2_PERF_DSPARK_ABSORB_BATCH" == 1 ]]; then
    [[ "$DRAFTS" == 1 && ( "$DRAFTER" == hybrid || "$DRAFTER" == dspark ) ]] || { echo "p72 draft optimizations require DSpark" >&2; return 1; }
  fi
  if [[ ! "$TF_INKLING2_PERF_VERIFY_MOE_V3_MIN_ROWS" =~ ^(0|1[6-9]|[2-5][0-9]|6[0-4])$ ]]; then
    echo "p72 verify MoE V3 threshold must be 0 or 16..64" >&2; return 1
  fi
  if [[ ! "$TF_INKLING2_PERF_VERIFY_MOE_V3_CTAS" =~ ^(0|[1-9][0-9]{1,3})$ ]]; then
    echo "p72 persistent CTAs must be 0 or 32..4096" >&2; return 1
  fi
  if (( TF_INKLING2_PERF_VERIFY_MOE_V3_CTAS != 0 && (TF_INKLING2_PERF_VERIFY_MOE_V3_CTAS < 32 || TF_INKLING2_PERF_VERIFY_MOE_V3_CTAS > 4096) )); then
    echo "p72 persistent CTAs must be 0 or 32..4096" >&2; return 1
  fi
  if (( TF_INKLING2_PERF_VERIFY_MOE_V3_MIN_ROWS != 0 )); then
    [[ "$TF_INKLING2_PROMPT_MOE_V2" == 1 && "$TF_INKLING2_PROMPT_MOE_V3" == 1 && "$TF_INKLING2_PROMPT_MOE_V2_MODE" == 0 && "$NATIVE_FP_DECODE" == 1 ]] || {
      echo "p72 wide V3 requires native 128-pair V2/V3 kernels" >&2; return 1; }
  elif (( TF_INKLING2_PERF_VERIFY_MOE_V3_CTAS != 0 )); then
    echo "persistent grid requires wide verification V3" >&2; return 1
  fi
  return 0
}
v3_print() {
  local key
  printf 'V3:'
  for key in "${V3_FLAGS[@]}"; do
    if [[ "${!key}" == 1 ]]; then printf ' %s' "$key"; fi
  done
  printf '\n'
}
