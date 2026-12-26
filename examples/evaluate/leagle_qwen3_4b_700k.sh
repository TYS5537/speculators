#!/bin/bash
# Evaluate LEAGLE or DAL from the repository checkout. No vLLM server is needed.
# DATASETS_ROOT must be the same JSONL file/directory used for DSpark evaluation.
# Edit RUN_DIR and OUTPUT_DIR below, or set DRAFT_MODEL to any saved epoch.
# The model architecture comes from that checkpoint; NUM_LAYERS/NUM_LOOPS do
# not change the manually selected checkpoint path.
set -euo pipefail

# Verified-prefix KV reuse is enabled; append --no-draft-kv-reuse for reference.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/hs_connectors/src:$REPO_ROOT:${PYTHONPATH:-}"

MODEL="${MODEL:-../../Qwen3-4B}"
NUM_LAYERS="${NUM_LAYERS:-1}"
NUM_LOOPS="${NUM_LOOPS:-1}"
RUN_DIR="./output/leagle_qwen3_4b_700k_5ep_d1_r1_fullvocab_5hs"
DRAFT_MODEL="${DRAFT_MODEL:-$RUN_DIR/checkpoints/checkpoint_best}"
SPEC_TOKENS="${SPEC_TOKENS:-}"  # Empty: 7 for shared weights, trained step count for independent decoders.
LEAGLE_BLOCK_SIZE="${LEAGLE_BLOCK_SIZE:-}"  # Empty inherits the checkpoint. K=7 and width=3 drafts 3+3+1.
TEMPERATURE="${TEMPERATURE:-1}"  # 0: greedy; >0: draft/target sampling.
CANDIDATE_HEAD="${CANDIDATE_HEAD:-auto}"  # Follow checkpoint; 0 forces dense, 1 uses the low-rank head.
CANDIDATE_RERANK="${CANDIDATE_RERANK:-auto}"  # Follow checkpoint; 1: exact rescore, 0: low-rank logits over the draft vocabulary.
CANDIDATE_SVD_RANK="${CANDIDATE_SVD_RANK:-}"  # Empty: off. Set 256 to derive a runtime head from existing LM weights; no training/config edits.
CANDIDATE_TOP_K="${CANDIDATE_TOP_K:-}"  # Exact rescore count. Empty: 128 for SVD, otherwise checkpoint value.
# Edit switches here or override them via the environment.
inference_settings=(
    LEAGLE_SPARSE_CANDIDATES=0  # Requires a candidate head with reranking.
    LEAGLE_STATIC_KV=0
    LEAGLE_REUSE_ROLLOUT_BUFFERS=0  # Requires static KV.
    LEAGLE_SHARED_ROLLOUT=0  # LEAGLE only. Packs QKV and batches RoPE across draft steps.
    LEAGLE_INPLACE_STEP_KV=0  # DAL only. Enables both KV switches above.
    LEAGLE_SWA_WINDOW_KV=0  # Crop to the visible window and skip masks for contiguous single-token steps.
    LEAGLE_SWA_RING_KV=0  # Shared SWA decoder. Enables window slicing and shared rollout.
    LEAGLE_DECODE_ATTENTION=0  # Single-query attention. Enables window slicing for SWA.
    LEAGLE_FUSED_INPUT=0  # Token lookup, both input norms and concatenation.
    LEAGLE_FAST_TEMP_ONE=0  # Direct FP32 softmax at temperature 1.
    LEAGLE_FUSED_SAMPLING=0  # Enables draft probability reuse. Sampling RNG may change.
    LEAGLE_SKIP_PROB_DIAGNOSTICS=0  # Keep observed acceptance counts and skip probability reports.
    LEAGLE_FUSED_FFN=0
    LEAGLE_FUSED_ADD_RMS_NORM=0  # Fuse residual addition with RMSNorm where supported.
    LEAGLE_FUSED_QK_ROPE=0  # LEAGLE only. Fuses Q/K RMSNorm and RoPE. Enables shared rollout.
    LEAGLE_REUSE_DRAFT_PROBS=0  # Reuse sampling probabilities during verification (temperature > 0).
    LEAGLE_REDUCE_HOST_SYNC=0
    LEAGLE_STATIC_TARGET_KV=0
    LEAGLE_SELECTIVE_TARGET_HIDDEN_STATES=0
    LEAGLE_SHARE_OUTPUT_HEAD=0
    PERSISTENT_WORKERS=0
)
ASCEND_DEVICES="${ASCEND_DEVICES:-0,1,2,3,4,5,6,7}"
DATASETS="${DATASETS:-gsm8k,math500,aime25,humaneval,mbpp,livecodebench,mt-bench,alpaca,arena-hard-v2}"
OUTPUT_DIR="${OUTPUT_DIR:-eval_leagle_5hs_temp1}"
DATASETS_ROOT="${DATASETS_ROOT:-../../DeepSpec/eval_datasets}"

cmd=(
    python scripts/evaluate/leagle_offline_eval.py
    --verifier-model "$MODEL" --draft-model "$DRAFT_MODEL"
    --datasets-root "$DATASETS_ROOT" --output-dir "$OUTPUT_DIR"
    --temperature "$TEMPERATURE"
    --max-new-tokens "${MAX_NEW_TOKENS:-2048}" --seed "${SEED:-980406}"
    --device "${DEVICE:-npu:0}" --dtype "${DTYPE:-bfloat16}"
    --draft-attn-impl sdpa --target-attn-impl sdpa
    --enable-thinking "${ENABLE_THINKING:-false}"
    --raw-prompt-mode "${RAW_PROMPT_MODE:-auto}"
)
if [[ -n "$SPEC_TOKENS" ]]; then cmd+=(--spec-tokens "$SPEC_TOKENS"); fi
if [[ -n "${DATASETS:-}" ]]; then cmd+=(--datasets "$DATASETS"); fi
if [[ -n "${MAX_SAMPLES:-}" ]]; then cmd+=(--max-samples "$MAX_SAMPLES"); fi
if [[ -n "${ASCEND_DEVICES:-}" ]]; then cmd+=(--ascend-devices "$ASCEND_DEVICES"); fi
case "$CANDIDATE_HEAD" in
    auto) ;;
    0)
        cmd+=(--no-candidate-head)
        if [[ -n "$CANDIDATE_TOP_K" || -n "$CANDIDATE_SVD_RANK" ]]; then
            echo 'CANDIDATE_TOP_K / CANDIDATE_SVD_RANK cannot be used with CANDIDATE_HEAD=0.' >&2; exit 2
        fi
        ;;
    1)
        cmd+=(--candidate-head)
        ;;
    *) echo 'CANDIDATE_HEAD must be auto, 0 or 1.' >&2; exit 2 ;;
esac
for setting in CANDIDATE_SVD_RANK CANDIDATE_TOP_K LEAGLE_BLOCK_SIZE; do
    if [[ -n "${!setting}" ]]; then
        if [[ ! "${!setting}" =~ ^[1-9][0-9]*$ ]]; then
            echo "$setting must be a positive integer or empty." >&2; exit 2
        fi
        flag="${setting,,}"
        cmd+=("--${flag//_/-}" "${!setting}")
    fi
done
case "$CANDIDATE_RERANK" in
    auto) ;;
    0) cmd+=(--no-candidate-rerank) ;;
    1) cmd+=(--candidate-rerank) ;;
    *) echo 'CANDIDATE_RERANK must be auto, 0 or 1.' >&2; exit 2 ;;
esac
for entry in "${inference_settings[@]}"; do
    setting=${entry%%=*}
    if [[ -z "${!setting:-}" ]]; then declare "$entry"; fi
    flag="${setting,,}"
    flag="${flag//_/-}"
    case "${!setting}" in
        0) cmd+=("--no-$flag") ;;
        1) cmd+=("--$flag") ;;
        *) echo "$setting must be 0 or 1." >&2; exit 2 ;;
    esac
done
case "${CHECK_GREEDY:-0}" in
    0) ;;
    1) cmd+=(--check-greedy) ;;
    *) echo 'CHECK_GREEDY must be 0 or 1.' >&2; exit 2 ;;
esac

echo "Evaluating $DRAFT_MODEL, temperature=$TEMPERATURE, candidate_head=$CANDIDATE_HEAD, candidate_rerank=$CANDIDATE_RERANK, svd_rank=${CANDIDATE_SVD_RANK:-off}, candidate_top_k=${CANDIDATE_TOP_K:-default}"
echo "Results: $OUTPUT_DIR"
exec "${cmd[@]}" "$@"
