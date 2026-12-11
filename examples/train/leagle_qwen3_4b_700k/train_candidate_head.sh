#!/bin/bash
# Train the low-rank head of an existing LEAGLE checkpoint. Start server.sh first.
set -euo pipefail

# Source draft, output and training budget
DRAFT_MODEL="${DRAFT_MODEL:-}"  # Required on a new run.
MODEL="${MODEL:-../../Qwen3-4B}"
DATA_PATH="${DATA_PATH:-../../datasets/open_perfectblend_qwen3_4b_700k}"
CANDIDATE_HEAD_RANK="${CANDIDATE_HEAD_RANK:-640}"
CANDIDATE_TOP_K="${CANDIDATE_TOP_K:-512}"
OUTPUT_DIR="${OUTPUT_DIR:-./output/leagle_candidate_r${CANDIDATE_HEAD_RANK}}"
RUN_NAME="${RUN_NAME:-leagle_candidate_r${CANDIDATE_HEAD_RANK}}"
MAX_ANCHORS="${MAX_ANCHORS:-}"  # Empty: all on a new run, saved setting on resume.
TTT_STEPS="${TTT_STEPS:-7}"
SEQ_LENGTH="${SEQ_LENGTH:-3072}"
EPOCHS="${EPOCHS:-5}"
LR="${LR:-6e-4}"
CANDIDATE_HEAD_INIT="${CANDIDATE_HEAD_INIT:-svd}"
CANDIDATE_HEAD_CHUNK_SIZE="${CANDIDATE_HEAD_CHUNK_SIZE:-32}"
CANDIDATE_HEAD_TRAIN_STRIDE="${CANDIDATE_HEAD_TRAIN_STRIDE:-}"  # Default 1 on a new run.

TRAIN_NPUS="${TRAIN_NPUS:-2,3,4,5,6,7}"
FSDP_SHARD="${FSDP_SHARD:-0}"
ACTIVATION_CHECKPOINTING="${ACTIVATION_CHECKPOINTING:-0}"
LEAGLE_SAFE_OPTIMIZATIONS="${LEAGLE_SAFE_OPTIMIZATIONS:-1}"
LEAGLE_NUMERICAL_OPTIMIZATIONS="${LEAGLE_NUMERICAL_OPTIMIZATIONS:-1}"
LEAGLE_LOSS_CHUNK_SIZE="${LEAGLE_LOSS_CHUNK_SIZE:-2048}"
LEAGLE_ATTN_CHUNK_SIZE="${LEAGLE_ATTN_CHUNK_SIZE:-2048}"
LEAGLE_TEACHER_CACHE_MB="${LEAGLE_TEACHER_CACHE_MB:-4096}"
LEAGLE_ATTENTION_MASK_CACHE_MB="${LEAGLE_ATTENTION_MASK_CACHE_MB:-2048}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"
PYTHON="${PYTHON:-python}"
RESUME="${RESUME:-0}"
DRY_RUN="${DRY_RUN:-0}"
LOG_FREQ="${LOG_FREQ:-10}"
VLLM_ENDPOINT="http://127.0.0.1:${VLLM_PORT:-8003}/v1"
HIDDEN_STATES_PATH="$OUTPUT_DIR/hidden_states"
PID_FILE="$OUTPUT_DIR/logs/train.pid"
CHECKPOINT_DIR="$OUTPUT_DIR/checkpoints"

export OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=2 ACLNN_CACHE_LIMIT=100000 NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0
export NO_PROXY=localhost,127.0.0.1,80.5.5.45,80.5.5.44,80.5.5.54
export no_proxy="$NO_PROXY"
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=34655
export GLOO_SOCKET_IFNAME=lo

fail() {
    echo "$1" >&2
    exit 2
}

for setting in FSDP_SHARD ACTIVATION_CHECKPOINTING RESUME DRY_RUN; do
    [[ "${!setting}" == 0 || "${!setting}" == 1 ]] || fail "$setting must be 0 or 1."
done
if [[ "$RESUME" == 0 && -z "$DRAFT_MODEL" ]]; then
    fail "Set DRAFT_MODEL to your existing LEAGLE checkpoint."
fi
[[ "$LOG_FREQ" =~ ^[1-9][0-9]*$ ]] || fail "LOG_FREQ must be a positive integer."
[[ "$TRAIN_NPUS" =~ ^[0-9]+(,[0-9]+)*$ ]] || fail "TRAIN_NPUS must be comma-separated device IDs."
IFS=',' read -r -a TRAIN_DEVICES <<< "$TRAIN_NPUS"

if [[ "$DRY_RUN" == 0 ]]; then
    if [[ "$RESUME" == 0 ]]; then
        for directory in "$MODEL" "$DATA_PATH" "$DRAFT_MODEL"; do
            [[ -d "$directory" ]] || fail "Model, prepared data or draft checkpoint not found: $directory"
        done
    fi
    if [[ -f "$PID_FILE" ]]; then
        read -r PREVIOUS_PID < "$PID_FILE" || true
        if [[ "${PREVIOUS_PID:-}" =~ ^[0-9]+$ ]] && kill -0 "$PREVIOUS_PID" 2>/dev/null; then
            fail "Trainer PID $PREVIOUS_PID is still running; refusing a second writer."
        fi
    fi
    if [[ "$RESUME" == 1 ]]; then
        [[ -f "$CHECKPOINT_DIR/run.yaml" ]] || fail "RESUME=1 requires the original checkpoints/run.yaml."
        compgen -G "$CHECKPOINT_DIR/*/training_state.json" >/dev/null ||
            fail "No saved training progress in $CHECKPOINT_DIR."
    elif [[ -e "$CHECKPOINT_DIR" || -e "$PID_FILE" ]]; then
        fail "Run directory already used: $OUTPUT_DIR; use RESUME=1 or a new OUTPUT_DIR."
    fi
    # Validate the stage/source before writing logs or hidden-state files.
    "$PYTHON" - "$DRAFT_MODEL" "$OUTPUT_DIR" "$RESUME" <<'PY'
import sys
from pathlib import Path

source, output = (Path(value).resolve() for value in sys.argv[1:3])
if sys.argv[3] == "1":
    import yaml

    with (output / "checkpoints/run.yaml").open(encoding="utf-8") as stream:
        saved = yaml.safe_load(stream)
    if isinstance(saved, dict):
        saved = saved.get("train", saved)
    if (
        not isinstance(saved, dict)
        or saved.get("speculator_type") != "leagle"
        or not isinstance(saved.get("draft"), dict)
        or not saved["draft"].get("candidate_head_only")
    ):
        raise SystemExit("RESUME=1 requires an existing candidate-only training run.")
elif source == output or source in output.parents or output in source.parents:
    raise SystemExit("OUTPUT_DIR must be separate from the source checkpoint tree.")
PY
    curl --noproxy '*' --connect-timeout 2 --max-time 5 -sf "$VLLM_ENDPOINT/models" >/dev/null ||
        fail "Target unavailable: start the paired server.sh first ($VLLM_ENDPOINT)."
    mkdir -p "$HIDDEN_STATES_PATH"
    HIDDEN_STATES_PATH="$(cd "$HIDDEN_STATES_PATH" && pwd -P)"
fi

if [[ "$RESUME" == 1 ]]; then
    TRAIN_ARGS=(
        --config "$CHECKPOINT_DIR/run.yaml" --resume-from-checkpoint
        --log-freq "$LOG_FREQ" --no-save-best --checkpoint-freq 1
        --save-path "$CHECKPOINT_DIR" --log-dir "$OUTPUT_DIR/tensorboard"
        --vllm-endpoint "$VLLM_ENDPOINT" --hidden-states-path "$HIDDEN_STATES_PATH"
    )
else
    TRAIN_ARGS=(
        --training-recipe upstream --loss-implementation "${LOSS_IMPLEMENTATION:-legacy}"
        --optimizer adamw --lr "$LR" --weight-decay "${WEIGHT_DECAY:-0.0}"
        --adam-beta1 "${ADAM_BETA1:-0.9}" --adam-beta2 "${ADAM_BETA2:-0.999}"
        --max-grad-norm "${MAX_GRAD_NORM:-1.0}"
        --scheduler-type "${SCHEDULER_TYPE:-cosine}" --scheduler-warmup-ratio "${WARMUP_RATIO:-0.04}"
        --verifier-name-or-path "$MODEL" --data-path "$DATA_PATH"
        --hidden-states-backend file --hidden-states-path "$HIDDEN_STATES_PATH"
        --vllm-endpoint "$VLLM_ENDPOINT" --save-path "$CHECKPOINT_DIR"
        --log-dir "$OUTPUT_DIR/tensorboard" --run-name "$RUN_NAME"
        --no-resume-from-checkpoint --checkpoint-freq 1
        --seed "${SEED:-42}" --epochs "$EPOCHS" --logger "${LOGGER:-tensorboard}" --log-freq "$LOG_FREQ"
        --total-seq-len "$SEQ_LENGTH" --train-data-ratio "${TRAIN_DATA_RATIO:-0.9}"
        --hidden-states-dtype bfloat16 --noise-std "${NOISE_STD:-0}"
        --speculator-type leagle --draft-attn-impl sdpa
        --ttt-steps "$TTT_STEPS" --ttt-step-loss-decay "${TTT_STEP_LOSS_DECAY:-1.0}"
        --loss-fn kl_div --on-missing generate --on-generate delete
        --from-pretrained "$DRAFT_MODEL" --candidate-head --candidate-head-only --candidate-rerank
        --candidate-head-init "$CANDIDATE_HEAD_INIT" --candidate-head-rank "$CANDIDATE_HEAD_RANK"
        --candidate-head-top-k "$CANDIDATE_TOP_K" --candidate-head-loss-weight "${CANDIDATE_HEAD_LOSS_WEIGHT:-1.0}"
        --candidate-head-chunk-size "$CANDIDATE_HEAD_CHUNK_SIZE"
    )
    if [[ "$FSDP_SHARD" == 1 ]]; then TRAIN_ARGS+=(--fsdp-shard); fi
    if [[ "$ACTIVATION_CHECKPOINTING" == 1 ]]; then TRAIN_ARGS+=(--activation-checkpointing); fi
fi
if [[ -n "$MAX_ANCHORS" ]]; then TRAIN_ARGS+=(--max-anchors "$MAX_ANCHORS"); fi
if [[ -n "${PROFILE_FREQ:-}" ]]; then TRAIN_ARGS+=(--profile-freq "$PROFILE_FREQ"); fi

# Optional runtime overrides apply to new and resumed runs.
switches=(
    LEAGLE_SAFE_OPTIMIZATIONS LEAGLE_NUMERICAL_OPTIMIZATIONS
    LEAGLE_REUSE_TRAINING_KV LEAGLE_CHUNKED_LOSS LEAGLE_SPARSE_ATTENTION LEAGLE_CANDIDATE_GRAD_ADDMM
    LEAGLE_TEACHER_CACHE LEAGLE_CACHE_FROZEN_HEAD_WEIGHTS LEAGLE_CACHE_TEACHER_INDICES LEAGLE_MASKED_HEAD
    LEAGLE_TEACHER_CACHE_SUPERVISED LEAGLE_SHARED_LOSS_NORMALIZATION LEAGLE_STREAM_MAIN_LOSS
    LEAGLE_CANDIDATE_BACKWARD_RECOMPUTE LEAGLE_ALIGN_CANDIDATE_CHUNKS LEAGLE_SELECTIVE_CHECKPOINT
    LEAGLE_CACHE_ATTENTION_MASKS LEAGLE_FSDP_KEEP_FORWARD_PARAMS LEAGLE_SHARE_OUTPUT_HEAD
    LEAGLE_DDP_GRADIENT_AS_BUCKET_VIEW LEAGLE_DDP_BATCHED_GRAD_COPY
)
for setting in "${switches[@]}"; do
    flag="${setting,,}"
    flag="${flag//_/-}"
    case "${!setting:-}" in
        '') ;;
        0) TRAIN_ARGS+=("--no-$flag") ;;
        1) TRAIN_ARGS+=("--$flag") ;;
        *) fail "$setting must be empty, 0 or 1." ;;
    esac
done
for setting in LEAGLE_LOSS_CHUNK_SIZE LEAGLE_ATTN_CHUNK_SIZE LEAGLE_TEACHER_CACHE_MB \
    LEAGLE_ATTENTION_MASK_CACHE_MB LEAGLE_DDP_BUCKET_CAP_MB CANDIDATE_HEAD_TRAIN_STRIDE; do
    value="${!setting:-}"
    if [[ -n "$value" ]]; then
        flag="${setting,,}"
        TRAIN_ARGS+=("--${flag//_/-}" "$value")
    fi
done

CMD=(env ASCEND_RT_VISIBLE_DEVICES="$TRAIN_NPUS"
    PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/hs_connectors/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
    "$PYTHON" -m torch.distributed.run
    --standalone --nproc_per_node "${#TRAIN_DEVICES[@]}" -m speculators.train "${TRAIN_ARGS[@]}")
if [[ "$DRY_RUN" == 1 ]]; then
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
fi
LOG_DIR="$OUTPUT_DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/train_$(date +%Y%m%d_%H%M%S)_$$.log"
nohup "${CMD[@]}" > "$LOG_FILE" 2>&1 &

TRAIN_PID=$!
echo "$TRAIN_PID" > "$PID_FILE"
echo "Started candidate-only training $RUN_NAME, PID $TRAIN_PID, NPUs $TRAIN_NPUS"
echo "Log: $LOG_FILE"
echo "TensorBoard: $OUTPUT_DIR/tensorboard"
echo "Checkpoints: $OUTPUT_DIR/checkpoints (epoch checkpoints retained; resume with RESUME=1)"
echo "Stop trainer: kill $TRAIN_PID; server.sh remains running independently."
echo "Run separately from other recipes using these NPUs; check the log for startup errors."
