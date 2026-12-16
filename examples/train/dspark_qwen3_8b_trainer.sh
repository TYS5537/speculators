#!/bin/bash
# Online DSpark Trainer for Qwen3-8B on Ascend NPU
#
# Trains against prepared Arrow data and an already-running vLLM server.
# DSpark uses the Markov and confidence heads.
#
# Usage: Keep copies beside common/, modify the configuration variables, then run:
#   bash examples/train/dspark_qwen3_8b_trainer.sh
#
# Note: This assumes your environment has torch_npu and an Ascend-compatible
# vLLM installation that supports hidden-state extraction.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common/ascend_training_env.sh"
configure_ascend_training_env
export NO_PROXY=localhost,127.0.0.1,80.5.5.45,80.5.5.44,80.5.5.54 no_proxy=localhost,127.0.0.1,80.5.5.45,80.5.5.44,80.5.5.54
# ============ Configuration ============
MODEL="/mnt/pipeline-data/beta_lab/weights/Qwen3-8B"
DATASET="sharegpt"                # sharegpt, ultrachat, or path to custom data
VLLM_PORT=8000
MAX_SAMPLES=5000
SEQ_LENGTH=8192
EPOCHS=10
LR=6e-4
LOGGER="tensorboard"

# DSpark-specific parameters
OUTPUT_DIR="${OUTPUT_DIR:-./output/dspark_qwen3_8b_sharegpt_ascend}"
BLOCK_SIZE=7
MAX_ANCHORS=512
NUM_LAYERS=5
DRAFT_VOCAB_SIZE=32000
TARGET_LAYER_IDS="1 9 17 25 33"  # Must match vLLM's eagle_aux_hidden_state_layer_ids
DRAFT_ATTN_IMPL="sdpa"     # Use eager/sdpa on hardware without flex attention.

MARKOV_RANK=256
MARKOV_HEAD_TYPE="vanilla"   # vanilla | gated | rnn

# ---- Confidence and loss ------------------------------------------------------
LOSS_FN='{"ce": 0.1, "tv": 0.9}'
CONFIDENCE_HEAD_ARGS=(--enable-confidence-head)
CONFIDENCE_SEQUENTIAL_FEATURE_ARGS=(--confidence-head-with-markov)
CONFIDENCE_HEAD_ALPHA=1.0
CONFIDENCE_LENGTH_ALPHA=0.0
CONFIDENCE_LOSS_WEIGHTING="match-draft"   # DSpark paper default; uniform is ablation
# Use --confidence-detach-features to keep confidence fully auxiliary.
CONFIDENCE_DETACH_FEATURES_ARGS=(--no-confidence-detach-features)
FIRST_ERROR_FOCAL_ALPHA=0.0
ADAPTIVE_LOSS="none"                  # none | cat | ssal
# Set SSAL_CURRICULUM_ARGS=(--ssal-curriculum) to enable decay→SSAL mix.
SSAL_CURRICULUM_ARGS=(--no-ssal-curriculum)
SSAL_CURRICULUM_START=0.1
SSAL_CURRICULUM_END=0.6


# Ascend NPU assignments (online training needs separate devices for vLLM/training)
VLLM_NPUS="0,1,2,3"
TRAIN_NPUS="4,5,6,7"
NUM_TRAIN_NPUS=4

# Extra vLLM arguments for Ascend. Remove --enforce-eager if your stack supports
# graph mode for this path.
#VLLM_EXTRA_ARGS=(--enforce-eager --data-parallel-size 4)
# =======================================

# Step 1: Prepare data
echo "=== Step 1: Preparing data ==="
# python scripts/prepare_data.py \
#     --model "$MODEL" \
#     --data "$DATASET" \
#     --output "$OUTPUT_DIR" \
#     --max-samples "$MAX_SAMPLES" \
#     --seq-length "$SEQ_LENGTH" \
#     --disable-thinking

# Step 3: Train the selected architecture against the live vLLM server
LOG_DIR="$OUTPUT_DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/train_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="$LOG_DIR/train.pid"

echo "=== Step 3: Training on Ascend NPU(s): $TRAIN_NPUS ==="
# The Arrow directory below must itself have been regenerated/prepared with
# --disable-thinking; training consumes its token IDs without re-rendering.
nohup env ASCEND_RT_VISIBLE_DEVICES="$TRAIN_NPUS" torchrun \
    --standalone --nproc_per_node "$NUM_TRAIN_NPUS" \
    scripts/train.py \
    --verifier-name-or-path "$MODEL" \
    --data-path "/mnt/pipeline-data/beta_lab/datasets/perfectblend-regenerated/processed_data" \
    --vllm-endpoint "http://localhost:${VLLM_PORT}/v1" \
    --save-path "$OUTPUT_DIR/checkpoints" \
    --draft-vocab-size "$DRAFT_VOCAB_SIZE" \
    --epochs "$EPOCHS" \
    --lr "$LR" \
    --logger "$LOGGER" \
    --total-seq-len "$SEQ_LENGTH" \
    --speculator-type dspark \
    --block-size "$BLOCK_SIZE" \
    --max-anchors "$MAX_ANCHORS" \
    --num-layers "$NUM_LAYERS" \
    --draft-attn-impl "$DRAFT_ATTN_IMPL" \
    --target-layer-ids $TARGET_LAYER_IDS \
    --markov-rank "$MARKOV_RANK" \
    --markov-head-type "$MARKOV_HEAD_TYPE" \
    "${CONFIDENCE_HEAD_ARGS[@]}" \
    "${CONFIDENCE_SEQUENTIAL_FEATURE_ARGS[@]}" \
    --loss-fn "$LOSS_FN" \
    --confidence-head-alpha "$CONFIDENCE_HEAD_ALPHA" \
    --confidence-length-alpha "$CONFIDENCE_LENGTH_ALPHA" \
    --confidence-loss-weighting "$CONFIDENCE_LOSS_WEIGHTING" \
    "${CONFIDENCE_DETACH_FEATURES_ARGS[@]}" \
    --first-error-focal-alpha "$FIRST_ERROR_FOCAL_ALPHA" \
    --adaptive-loss "$ADAPTIVE_LOSS" \
    "${SSAL_CURRICULUM_ARGS[@]}" \
    --ssal-curriculum-start "$SSAL_CURRICULUM_START" \
    --ssal-curriculum-end "$SSAL_CURRICULUM_END" \
    --on-missing generate \
    --on-generate delete \
    > "$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"

echo "Log file: $LOG_FILE"
echo "TensorBoard: tensorboard --logdir ./logs --host 0.0.0.0 --port 6006"
echo "View log with: tail -f $LOG_FILE"
echo "Stop with: kill \$(cat $PID_FILE)"
