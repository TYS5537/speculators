#!/bin/bash
# Run from the repository root. LEAGLE and DSpark share this Qwen3-4B cache.
set -euo pipefail

SERVER="$(dirname "$0")/server.sh"
# Training resume settings must not change the five taps of this shared cache.
unset RESUME DRAFT_MODEL
export VLLM_NPUS="${VLLM_NPUS:-0,1,2,3,4,5,6,7}"
CONCURRENCY="${CONCURRENCY:-128}"
DATA_PATH="${DATA_PATH:-../../datasets/open_perfectblend_qwen3_4b_700k}"
SPECZIP_CACHE="${SPECZIP_CACHE:-$PWD/zipped_hs/qwen3_4b_700k}"
# Keep staging on the cache filesystem, separate from training and packed rows.
export OUTPUT_DIR="${SPECZIP_CACHE%/}.generation"
CALIBRATION_DIR="$OUTPUT_DIR/calibration"

if (( $# )) || [[ ! "$CONCURRENCY" =~ ^[1-9][0-9]*$ ||
                  ! "${MAX_SAMPLES:-1}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: [VLLM_NPUS=0,1] [CONCURRENCY=32] [MAX_SAMPLES=256] bash $0" >&2
    exit 2
fi
if [[ ! -d "$DATA_PATH" ]]; then
    echo "Missing preprocessed dataset: $DATA_PATH" >&2
    exit 2
fi

CLIENT=(--generate-offline-data --preprocessed-data "$DATA_PATH"
    --concurrency "$CONCURRENCY" --validate-outputs --fail-on-error)
echo "Offline HS generation on NPUs $VLLM_NPUS, concurrency $CONCURRENCY"
echo "SpecZip cache: $SPECZIP_CACHE"

# Only fit a new codec for a fresh cache. An explicit codec must already exist.
CODEC="${SPECZIP_CODEC:-$SPECZIP_CACHE/speczip.safetensors}"
if [[ -z "${SPECZIP_CODEC:-}" && ! -f "$CODEC" ]]; then
    echo "Calibrating SpecZip on the first 256 training samples."
    SPECZIP_CODEC="" bash "$SERVER" "${CLIENT[@]}" --output "$CALIBRATION_DIR" --max-samples 256
    "${PYTHON:-python}" scripts/speczip.py --fit-only \
        --input-dir "$CALIBRATION_DIR" --output-dir "$SPECZIP_CACHE" \
        --ratio "${SPECZIP_RATIO:-16}" --teacher-compression "${TEACHER_COMPRESSION:-bf16}"
else
    echo "Using existing codebook settings: $CODEC"
fi

export SPECZIP_CODEC="$CODEC"
[[ -n "${MAX_SAMPLES:-}" ]] && CLIENT+=(--max-samples "$MAX_SAMPLES")
exec bash "$SERVER" "${CLIENT[@]}" --output "$SPECZIP_CACHE"
