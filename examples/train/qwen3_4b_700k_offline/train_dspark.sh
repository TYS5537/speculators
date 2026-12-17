#!/usr/bin/env bash
# Qwen3-4B DSpark on the same SpecZip cache. Run from the repository root.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common/qwen3_4b_offline.sh"

launch_offline dspark 10 \
    --training-recipe legacy --log-freq "${LOG_FREQ:-1}" \
    --num-layers 5 --full-attention-indices 0 1 2 3 4 --block-size "${BLOCK_SIZE:-7}" \
    --markov-rank "${MARKOV_RANK:-256}" --markov-head-type vanilla \
    --enable-confidence-head --confidence-head-with-markov \
    --confidence-head-alpha 1.0 --confidence-length-alpha 0.0 \
    --confidence-loss-weighting match-draft --no-confidence-detach-features \
    --first-error-focal-alpha 0.0 --adaptive-loss none \
    --no-ssal-curriculum --ssal-curriculum-start 0.1 --ssal-curriculum-end 0.6
