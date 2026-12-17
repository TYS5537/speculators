#!/usr/bin/env bash
# Run from the repository root with raw chats. Both offline trainers share the result.
set -euo pipefail
unset RESUME DRAFT_MODEL
export PYTHONPATH="$PWD/src:$PWD/hs_connectors/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_NPUS="${VLLM_NPUS:-0,1,2,3,4,5,6,7}"
RESAMPLED_DIR="${RESAMPLED_DIR:-./resampled_hs/qwen3_4b_700k}"
export OUTPUT_DIR="${RESAMPLED_DIR%/}.generation"
CONCURRENCY="${CONCURRENCY:-32}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
if (( $# )) || [[ ! "$CONCURRENCY" =~ ^[1-9][0-9]*$ ||
                  ! "$MAX_TOKENS" =~ ^[1-9][0-9]*$ ||
                  ! "${MAX_SAMPLES:-1}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: [SOURCE_DATASET=chats.jsonl] [MAX_SAMPLES=64] [MAX_TOKENS=8192] [CONCURRENCY=32] bash $0" >&2
    exit 2
fi
if [[ -n "${SPECZIP_RATIO:-}${TEACHER_COMPRESSION:-}${TEACHER_THRESHOLD:-}" ]]; then
    echo "This recipe uses raw BF16 by default. To opt into lossy compression, supply only SPECZIP_CODEC." >&2
    exit 2
fi
if [[ -n "${SPECZIP_CODEC:-}" ]]; then
    echo "Using lossy SpecZip settings from $SPECZIP_CODEC" >&2
else
    echo "Saving full BF16 auxiliary and teacher hidden states."
fi
CLIENT=(--resample-and-generate --dataset "${SOURCE_DATASET:-open-perfectblend}"
    --output-dir "$RESAMPLED_DIR" --concurrency "$CONCURRENCY" --max-tokens "$MAX_TOKENS")
[[ -n "${MAX_SAMPLES:-}" ]] && CLIENT+=(--max-samples "$MAX_SAMPLES")
exec bash "$(dirname "$0")/server.sh" "${CLIENT[@]}"
