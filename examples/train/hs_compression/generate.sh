#!/bin/bash
# Run from the repository root. LEAGLE and DSpark share this Qwen3-4B cache.
set -euo pipefail

# Use this checkout for both extraction passes and the SpecZip fit, even if
# the Python environment contains an older installation.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/hs_connectors/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
SERVER="$REPO_ROOT/examples/train/leagle_qwen3_4b_700k/server.sh"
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
case "${TEACHER_COMPRESSION:-bf16}" in
    topk)
        TEACHER_ARGS=(--teacher-model "${MODEL:-../../Qwen3-4B}"
            --teacher-threshold "${TEACHER_THRESHOLD:-0.999}") ;;
    bf16|fp8)
        TEACHER_ARGS=()
        if [[ -n "${TEACHER_THRESHOLD:-}" ]]; then
            echo "TEACHER_THRESHOLD requires TEACHER_COMPRESSION=topk" >&2
            exit 2
        fi ;;
    *) echo "TEACHER_COMPRESSION must be bf16, fp8 or topk" >&2; exit 2 ;;
esac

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
        --ratio "${SPECZIP_RATIO:-16}" --teacher-compression "${TEACHER_COMPRESSION:-bf16}" \
        "${TEACHER_ARGS[@]}"
else
    echo "Using existing codebook settings: $CODEC"
    if [[ -n "${TEACHER_COMPRESSION:-}" && -f "$CODEC" ]]; then
        "${PYTHON:-python}" - "$CODEC" "$TEACHER_COMPRESSION" "${TEACHER_THRESHOLD:-}" <<'PY'
import sys
from hs_connectors.speczip import SpecZipCodec

path, mode, threshold = sys.argv[1:]
codec = SpecZipCodec.load(path)
if codec.teacher_compression != mode or (threshold and float(threshold) != codec.teacher_threshold):
    sys.exit("Teacher settings conflict with the existing codebook. Select a new SPECZIP_CACHE.")
PY
    fi
fi

export SPECZIP_CODEC="$CODEC"
[[ -n "${MAX_SAMPLES:-}" ]] && CLIENT+=(--max-samples "$MAX_SAMPLES")
exec bash "$SERVER" "${CLIENT[@]}" --output "$SPECZIP_CACHE"
