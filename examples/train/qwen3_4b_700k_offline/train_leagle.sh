#!/usr/bin/env bash
# Qwen3-4B LEAGLE on the SpecZip cache. Run from the repository root.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/qwen3_4b_offline.sh"

NUM_LAYERS="${NUM_LAYERS:-1}"
[[ "$NUM_LAYERS" =~ ^[1-9][0-9]*$ ]] || fail "NUM_LAYERS must be a positive integer."
FULL_ATTENTION_INDICES=()
for ((i=0; i<NUM_LAYERS; i++)); do FULL_ATTENTION_INDICES+=("$i"); done

launch_offline leagle 5 \
    --training-recipe upstream --log-freq "${LOG_FREQ:-10}" \
    --num-layers "$NUM_LAYERS" --num-loops "${NUM_LOOPS:-1}" --loop-mode "${LOOP_MODE:-full}" \
    --full-attention-indices "${FULL_ATTENTION_INDICES[@]}" --draft-arch qwen3 \
    --draft-vocab-size 151936 --token-freq-path "$DATA_PATH/token_freq.pt" \
    --no-norm-before-fc --norm-output --no-embed-requires-grad \
    --ttt-steps "${TTT_STEPS:-7}" --ttt-step-loss-decay 1.0 --no-leagle-loop-hs-loss \
    --leagle-safe-optimizations --leagle-numerical-optimizations \
    --leagle-attn-chunk-size "${LEAGLE_ATTN_CHUNK_SIZE:-2048}" \
    --leagle-loss-chunk-size "${LEAGLE_LOSS_CHUNK_SIZE:-2048}" \
    --leagle-attention-mask-cache-mb "${LEAGLE_ATTENTION_MASK_CACHE_MB:-2048}" \
    --leagle-teacher-cache-mb "${LEAGLE_TEACHER_CACHE_MB:-4096}"
