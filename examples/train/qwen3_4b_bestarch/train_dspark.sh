#!/bin/bash
# DSpark: bs7-to-bs15 finetuning with AdamW and BF16 autocast.
# Run from the repository root. Edit this file directly; no shared settings.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/hs_connectors/src"

export OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=2 ACLNN_CACHE_LIMIT=100000 NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0
export NO_PROXY=localhost,127.0.0.1,80.5.5.45,80.5.5.44,80.5.5.54
export no_proxy="$NO_PROXY"
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=34655
export GLOO_SOCKET_IFNAME=lo

# ============ Configuration ============
MODEL="../../Qwen3-4B"
DRAFT_MODEL="${DRAFT_MODEL:-/mnt/s00969542/Dspark_next/speculators/output/dspark_qwen3_4b_perfectblend_ascend_dspark_wholevocab/checkpoints/4}"
DATA_PATH="../../datasets/open_perfectblend_qwen3_4b_700k"
OUTPUT_DIR="./output/qwen3_4b_dspark_bs15_2stage"
RUN_NAME="dspark_bs15_2stage"
VLLM_PORT=8001
VLLM_ENDPOINT="http://127.0.0.1:${VLLM_PORT}/v1"
TRAIN_NPUS="2,3,4,5,6,7"
NUM_TRAIN_NPUS=6  # Must match the number of devices in TRAIN_NPUS.

SEQ_LENGTH=3072
EPOCHS=5
SEED=42
LOGGER="tensorboard"
LR=6e-4
WEIGHT_DECAY=0.0
SCHEDULER_TYPE="cosine"
WARMUP_RATIO=0.04
BLOCK_SIZE=15
MAX_ANCHORS=512
NUM_LAYERS=5
TARGET_LAYER_IDS=(1 9 17 25 33)
FULL_ATTENTION_INDICES=(0 1 2 3 4)
DRAFT_ATTN_IMPL="sdpa"
MARKOV_RANK=256
MARKOV_HEAD_TYPE="vanilla"
LOSS_FN='{"ce": 0.1, "tv": 0.9}'
LOSS_CHUNK_SIZE="${LOSS_CHUNK_SIZE:-0}"

# Model architecture comes from the checkpoint when finetuning existing weights.
if [[ -n "$DRAFT_MODEL" ]]; then
    MODEL_INIT_ARGS=(--from-pretrained "$DRAFT_MODEL")
else
    MODEL_INIT_ARGS=(
        --num-layers "$NUM_LAYERS"
        --target-layer-ids "${TARGET_LAYER_IDS[@]}"
        --full-attention-indices "${FULL_ATTENTION_INDICES[@]}"
        --markov-rank "$MARKOV_RANK" --markov-head-type "$MARKOV_HEAD_TYPE"
        --enable-confidence-head --confidence-head-with-markov
    )
fi

# ============ Launch ============
# Fresh-run comparisons: never resume a different optimizer's state.
if [[ ! "$TRAIN_NPUS" =~ ^[0-9]+(,[0-9]+)*$ ||
      ! "$NUM_TRAIN_NPUS" =~ ^[1-9][0-9]*$ ||
      "$NUM_TRAIN_NPUS" != "$(awk -F, '{print NF}' <<< "$TRAIN_NPUS")" ]]; then
    echo "TRAIN_NPUS and NUM_TRAIN_NPUS must list/count the same devices." >&2
    exit 2
fi
if [[ ! -d "$DATA_PATH" ]]; then
    echo "Prepared Arrow data not found: $DATA_PATH" >&2
    exit 2
fi
if [[ -e "$OUTPUT_DIR/checkpoints" || -e "$OUTPUT_DIR/logs/train.pid" ]]; then
    echo "Run directory already used: $OUTPUT_DIR; choose a new OUTPUT_DIR." >&2
    exit 2
fi
if ! curl --noproxy '*' --connect-timeout 2 --max-time 5 -sf \
    "${VLLM_ENDPOINT%/}/models" > /dev/null; then
    echo "Target unavailable: start server.sh first ($VLLM_ENDPOINT)." >&2
    exit 2
fi

LOG_DIR="$OUTPUT_DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/train_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="$LOG_DIR/train.pid"

nohup env ASCEND_RT_VISIBLE_DEVICES="$TRAIN_NPUS" torchrun \
    --standalone --nproc_per_node "$NUM_TRAIN_NPUS" \
    -m speculators.train \
    --training-recipe legacy \
    --loss-implementation legacy \
    --loss-chunk-size "$LOSS_CHUNK_SIZE" \
    --hidden-states-dtype bfloat16 \
    --optimizer adamw \
    --lr "$LR" --weight-decay "$WEIGHT_DECAY" \
    --scheduler-type "$SCHEDULER_TYPE" --scheduler-warmup-ratio "$WARMUP_RATIO" \
    --verifier-name-or-path "$MODEL" \
    --data-path "$DATA_PATH" \
    --vllm-endpoint "$VLLM_ENDPOINT" \
    --save-path "$OUTPUT_DIR/checkpoints" \
    --log-dir "$OUTPUT_DIR/tensorboard" --run-name "$RUN_NAME" \
    --no-resume-from-checkpoint \
    --seed "$SEED" --epochs "$EPOCHS" --logger "$LOGGER" \
    --total-seq-len "$SEQ_LENGTH" --speculator-type dspark \
    --block-size "$BLOCK_SIZE" --max-anchors "$MAX_ANCHORS" \
    "${MODEL_INIT_ARGS[@]}" --draft-attn-impl "$DRAFT_ATTN_IMPL" \
    --loss-fn "$LOSS_FN" \
    --confidence-head-alpha 1.0 \
    --on-missing generate --on-generate delete \
    > "$LOG_FILE" 2>&1 &

TRAIN_PID=$!
echo "$TRAIN_PID" > "$PID_FILE"
echo "Started $RUN_NAME, PID $TRAIN_PID, NPUs $TRAIN_NPUS"
echo "Log: $LOG_FILE"
echo "TensorBoard: $OUTPUT_DIR/tensorboard"
echo "Stop: kill $TRAIN_PID"
echo "Wait for this training process to finish before starting another run on these NPUs."
