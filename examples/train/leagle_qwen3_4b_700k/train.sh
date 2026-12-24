#!/bin/bash
# Start the paired server.sh or set SPECZIP_CACHE to a complete offline cache.
set -euo pipefail

# Model, data and training budget
MODEL="${MODEL:-../../Qwen3-4B}"
DATA_PATH="${DATA_PATH:-../../datasets/open_perfectblend_qwen3_4b_700k}"
DRAFT_MODEL="${DRAFT_MODEL:-}"      # Set to warm-start from a saved draft.
NUM_LAYERS="${NUM_LAYERS:-1}"
SLIDING_WINDOW="${SLIDING_WINDOW:-0}"  # New drafts: 0 = full attention, positive = window in tokens.
NUM_LOOPS="${NUM_LOOPS:-1}"
LOOP_MODE="${LOOP_MODE:-full}"      # full, attn or ffn
TTT_STEPS="${TTT_STEPS:-}"          # New draft: 7. Existing draft: inherit.
LEAGLE_BLOCK_SIZE="${LEAGLE_BLOCK_SIZE:-}"  # Tokens per decoder call. Blank inherits, 1 is token AR.
RESUME="${RESUME:-0}"
if [[ "$RESUME" == 0 ]]; then
    MAX_ANCHORS="${MAX_ANCHORS:-3072}"  # 0 uses all anchors. Resume inherits the saved value.
fi
EPOCHS="${EPOCHS:-5}"
SEQ_LENGTH="${SEQ_LENGTH:-3072}"
LR="${LR:-6e-4}"
DEFAULT_LOSS_FN='{"ce": 0.1, "tv": 0.9}'
TARGET_LAYER_IDS=(1 9 17 25 33)
DRAFT_VOCAB_SIZE="${DRAFT_VOCAB_SIZE:-151936}"

# Fresh LEAGLE drafts use the SlimSpec main output head.
head_settings=(
    CANDIDATE_HEAD=1
    CANDIDATE_RERANK=0
    CANDIDATE_HEAD_RANK=""    # Blank uses hidden size / 8 (320 for Qwen3-4B).
    CANDIDATE_TOP_K=128
    CANDIDATE_HEAD_LOSS_WEIGHT=1.0
    CANDIDATE_HEAD_CHUNK_SIZE=32
)
candidate_settings=(
    CANDIDATE_HEAD_ONLY=0
    CANDIDATE_HEAD_INIT=svd
)

# Devices, execution and chunk sizes. Blank replay settings inherit the run policy.
TRAIN_NPUS="${TRAIN_NPUS:-2,3,4,5,6,7}"
NUM_WORKERS="${NUM_WORKERS:-16}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"
VLLM_ENDPOINT="http://127.0.0.1:${VLLM_PORT:-8003}/v1"
FSDP_SHARD="${FSDP_SHARD:-0}"
ACTIVATION_CHECKPOINTING="${ACTIVATION_CHECKPOINTING:-0}"
LEAGLE_SAFE_OPTIMIZATIONS="${LEAGLE_SAFE_OPTIMIZATIONS:-1}"
LEAGLE_NUMERICAL_OPTIMIZATIONS="${LEAGLE_NUMERICAL_OPTIMIZATIONS:-1}"
LEAGLE_ATTN_CHUNK_SIZE="${LEAGLE_ATTN_CHUNK_SIZE:-4096}"
LEAGLE_LOSS_CHUNK_SIZE="${LEAGLE_LOSS_CHUNK_SIZE:-4096}"
LEAGLE_CHECKPOINT_ATTN_CHUNKS="${LEAGLE_CHECKPOINT_ATTN_CHUNKS:-}"
LEAGLE_CHECKPOINT_LOSS_CHUNKS="${LEAGLE_CHECKPOINT_LOSS_CHUNKS:-}"
LEAGLE_ATTENTION_MASK_CACHE_MB="${LEAGLE_ATTENTION_MASK_CACHE_MB:-4096}"
LEAGLE_TEACHER_CACHE_MB="${LEAGLE_TEACHER_CACHE_MB:-4096}"
LEAGLE_ASCEND_VECTOR_LOSS="${LEAGLE_ASCEND_VECTOR_LOSS:-0}"
LEAGLE_LOOP_HS_LOSS="${LEAGLE_LOOP_HS_LOSS:-0}"
LOG_FREQ="${LOG_FREQ:-10}"
DRY_RUN="${DRY_RUN:-0}"

# Existing drafts inherit their head. Environment overrides take precedence.
if [[ "$RESUME" == 0 && -z "$DRAFT_MODEL" ]]; then
    candidate_settings+=("${head_settings[@]}")
fi
for entry in "${candidate_settings[@]}"; do
    key=${entry%%=*}
    if [[ -z "${!key:-}" ]]; then declare "$entry"; fi
done

fail() {
    echo "$*" >&2
    exit 2
}
[[ "$SLIDING_WINDOW" =~ ^(0|[1-9][0-9]*)$ ]] || fail 'SLIDING_WINDOW must be 0 or a positive integer.'
if [[ "$SLIDING_WINDOW" != 0 && ( "$RESUME" == 1 || -n "$DRAFT_MODEL" ) ]]; then
    echo 'Ignoring SLIDING_WINDOW for an existing draft. Using saved attention settings.' >&2
fi
[[ "${LEAGLE_LATENT_ROLLOUT:-0}" == 0 ]] ||
    fail 'LEAGLE_LATENT_ROLLOUT was removed. Unset it to train an autoregressive draft.'
case "$LOOP_MODE" in
    full) LOOP_SUFFIX="" ;;
    attn|ffn) LOOP_SUFFIX="_${LOOP_MODE}" ;;
    *) fail 'LOOP_MODE must be full, attn or ffn.' ;;
esac
DEFAULT_RUN_NAME="leagle_qwen3_4b_700k_5ep_d${NUM_LAYERS}_r${NUM_LOOPS}${LOOP_SUFFIX}_fullvocab_5hs"
if [[ -n "$DRAFT_MODEL" && "$CANDIDATE_HEAD_ONLY" == 0 ]]; then
    DEFAULT_RUN_NAME="leagle_qwen3_4b_finetune${TTT_STEPS:+_ttt$TTT_STEPS}"
else
    TTT_STEPS="${TTT_STEPS:-7}"
fi
OUTPUT_DIR="${OUTPUT_DIR:-./output/$DEFAULT_RUN_NAME}"
RUN_NAME="${RUN_NAME:-$DEFAULT_RUN_NAME}"
CHECKPOINTS="$OUTPUT_DIR/checkpoints"
LOG_DIR="$OUTPUT_DIR/logs"
PID_FILE="$LOG_DIR/train.pid"
HIDDEN_STATES_PATH="${SPECZIP_CACHE:-$OUTPUT_DIR/hidden_states}"
HS_ARGS=(--hidden-states-backend file --on-missing generate --on-generate delete)
if [[ -n "${SPECZIP_CACHE:-}" ]]; then
    HS_ARGS=(--hidden-states-backend speczip --on-missing raise)
fi
TOKEN_FREQ_PATH="$DATA_PATH/token_freq.pt"

for setting in FSDP_SHARD ACTIVATION_CHECKPOINTING RESUME DRY_RUN CANDIDATE_HEAD_ONLY LEAGLE_ASCEND_VECTOR_LOSS; do
    [[ "${!setting}" == 0 || "${!setting}" == 1 ]] || fail "$setting must be 0 or 1."
done
for setting in CANDIDATE_HEAD CANDIDATE_RERANK; do
    [[ "${!setting:-}" =~ ^[01]?$ ]] || fail "$setting must be 0 or 1."
done
if [[ "$RESUME" == 0 ]]; then
    [[ -z "$TTT_STEPS" || "$TTT_STEPS" =~ ^[1-9][0-9]*$ ]] || fail 'TTT_STEPS must be a positive integer.'
    if [[ -d "$DRAFT_MODEL" ]]; then
        weights=("$DRAFT_MODEL"/*.safetensors)
        bins=("$DRAFT_MODEL"/*.bin)
        [[ -f "$DRAFT_MODEL/config.json" && ( -f "${weights[0]}" || -f "${bins[0]}" ) ]] ||
            fail "DRAFT_MODEL must contain a LEAGLE config.json and trained model weights: $DRAFT_MODEL"
    fi
    if [[ "$CANDIDATE_HEAD_ONLY" == 1 ]]; then
        [[ -n "$DRAFT_MODEL" && "${CANDIDATE_RERANK:-}" != 0 ]] ||
            fail 'Candidate-only training requires DRAFT_MODEL and CANDIDATE_RERANK=1.'
        CANDIDATE_HEAD=1
        CANDIDATE_RERANK=1
    fi
fi
[[ "$LOG_FREQ" =~ ^[1-9][0-9]*$ ]] || fail 'LOG_FREQ must be a positive integer.'
[[ "$NUM_LAYERS" =~ ^[1-9][0-9]*$ && "$NUM_LOOPS" =~ ^[1-9][0-9]*$ ]] ||
    fail 'NUM_LAYERS and NUM_LOOPS must be positive integers.'
[[ "$TRAIN_NPUS" =~ ^[0-9]+(,[0-9]+)*$ ]] || fail 'TRAIN_NPUS must be comma-separated device IDs.'
IFS=',' read -r -a TRAIN_DEVICES <<< "$TRAIN_NPUS"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=2 ACLNN_CACHE_LIMIT=100000 NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0
export NO_PROXY=localhost,127.0.0.1,80.5.5.45,80.5.5.44,80.5.5.54
export no_proxy="$NO_PROXY" MASTER_ADDR=127.0.0.1 MASTER_PORT=34655 GLOO_SOCKET_IFNAME=lo

if [[ "$DRY_RUN" == 0 ]]; then
    if [[ "$RESUME" == 0 ]]; then
        [[ -d "$MODEL" && -d "$DATA_PATH" ]] ||
            fail 'Model or prepared Arrow data not found; check MODEL and DATA_PATH from the repository root.'
        if [[ -z "$DRAFT_MODEL" && ! -f "$TOKEN_FREQ_PATH" ]] &&
           [[ ! -f "$DATA_PATH/d2t-${DRAFT_VOCAB_SIZE}.npy" || ! -f "$DATA_PATH/t2d-${DRAFT_VOCAB_SIZE}.npy" ]]; then
            fail "Need $TOKEN_FREQ_PATH or paired d2t-${DRAFT_VOCAB_SIZE}.npy/t2d-${DRAFT_VOCAB_SIZE}.npy in DATA_PATH."
        fi
    fi
    if [[ -f "$PID_FILE" ]]; then
        read -r previous_pid < "$PID_FILE" || true
        if [[ "${previous_pid:-}" =~ ^[0-9]+$ ]] && kill -0 "$previous_pid" 2>/dev/null; then
            fail "Trainer PID $previous_pid is still running; refusing a second writer."
        fi
    fi
    if [[ "$RESUME" == 1 ]]; then
        [[ -f "$CHECKPOINTS/run.yaml" ]] || fail 'RESUME=1 requires the original checkpoints/run.yaml.'
        if ! compgen -G "$CHECKPOINTS/*/training_state.json" >/dev/null &&
           ! compgen -G "$CHECKPOINTS/.previous-*/training_state.json" >/dev/null; then
            fail "No saved training progress in $CHECKPOINTS."
        fi
    elif [[ -e "$CHECKPOINTS" || -e "$PID_FILE" ]]; then
        fail "Run directory already used: $OUTPUT_DIR; use RESUME=1 or a new OUTPUT_DIR."
    fi
    if [[ -n "${SPECZIP_CACHE:-}" ]]; then
        [[ -f "$SPECZIP_CACHE/speczip.safetensors" ]] || fail "Missing SpecZip codebook in $SPECZIP_CACHE."
    else
        curl --noproxy '*' --connect-timeout 2 --max-time 5 -sf "$VLLM_ENDPOINT/models" >/dev/null ||
            fail "Target unavailable: start the paired server.sh first ($VLLM_ENDPOINT)."
        mkdir -p "$HIDDEN_STATES_PATH"
    fi
    HIDDEN_STATES_PATH="$(cd "$HIDDEN_STATES_PATH" && pwd -P)"
fi

if [[ "$RESUME" == 1 ]]; then
    TRAIN_ARGS=(--config "$CHECKPOINTS/run.yaml" --resume-from-checkpoint
        --log-freq "$LOG_FREQ" --no-save-best --checkpoint-freq 1
        --save-path "$CHECKPOINTS" --log-dir "$OUTPUT_DIR/tensorboard"
        --vllm-endpoint "$VLLM_ENDPOINT" --hidden-states-path "$HIDDEN_STATES_PATH")
    if [[ -n "${SPECZIP_CACHE:-}" ]]; then TRAIN_ARGS+=("${HS_ARGS[@]}"); fi
else
    TRAIN_ARGS=(
        --training-recipe upstream --loss-implementation "${LOSS_IMPLEMENTATION:-legacy}"
        --optimizer adamw --lr "$LR" --weight-decay "${WEIGHT_DECAY:-0.0}"
        --adam-beta1 "${ADAM_BETA1:-0.9}" --adam-beta2 "${ADAM_BETA2:-0.999}"
        --max-grad-norm "${MAX_GRAD_NORM:-1.0}"
        --scheduler-type "${SCHEDULER_TYPE:-cosine}" --scheduler-warmup-ratio "${WARMUP_RATIO:-0.04}"
        --verifier-name-or-path "$MODEL" --data-path "$DATA_PATH"
        "${HS_ARGS[@]}" --hidden-states-path "$HIDDEN_STATES_PATH"
        --vllm-endpoint "$VLLM_ENDPOINT" --save-path "$CHECKPOINTS"
        --log-dir "$OUTPUT_DIR/tensorboard" --run-name "$RUN_NAME" --no-resume-from-checkpoint --checkpoint-freq 1
        --seed "${SEED:-42}" --epochs "$EPOCHS" --logger "${LOGGER:-tensorboard}" --log-freq "$LOG_FREQ"
        --total-seq-len "$SEQ_LENGTH" --train-data-ratio "${TRAIN_DATA_RATIO:-0.9}"
        --num-workers "$NUM_WORKERS" --prefetch-factor "$PREFETCH_FACTOR"
        --hidden-states-dtype bfloat16 --noise-std "${NOISE_STD:-0.05}"
        --speculator-type leagle --draft-attn-impl sdpa --ttt-step-loss-decay "${TTT_STEP_LOSS_DECAY:-1.0}"
        --loss-fn "${LOSS_FN:-$DEFAULT_LOSS_FN}"
    )
    if [[ -n "$TTT_STEPS" ]]; then TRAIN_ARGS+=(--ttt-steps "$TTT_STEPS"); fi
    if [[ -n "$DRAFT_MODEL" ]]; then
        TRAIN_ARGS+=(--from-pretrained "$DRAFT_MODEL")
        if [[ "$CANDIDATE_HEAD_ONLY" == 1 ]]; then
            TRAIN_ARGS+=(--candidate-head-only --candidate-head-init "$CANDIDATE_HEAD_INIT")
        fi
    else
        TRAIN_ARGS+=(--num-layers "$NUM_LAYERS" --num-loops "$NUM_LOOPS" --loop-mode "$LOOP_MODE"
            --draft-arch qwen3 --draft-vocab-size "$DRAFT_VOCAB_SIZE" --token-freq-path "$TOKEN_FREQ_PATH"
            --target-layer-ids "${TARGET_LAYER_IDS[@]}"
            --no-norm-before-fc --norm-output --no-embed-requires-grad)
        if [[ "$SLIDING_WINDOW" == 0 ]]; then
            TRAIN_ARGS+=(--full-attention-indices)
            for ((i=0; i<NUM_LAYERS; i++)); do TRAIN_ARGS+=("$i"); done
        else
            TRAIN_ARGS+=(--sliding-window "$SLIDING_WINDOW")
        fi
    fi
    if [[ "${CANDIDATE_HEAD:-}" == 0 ]]; then
        TRAIN_ARGS+=(--no-candidate-head)
    else
        if [[ "${CANDIDATE_HEAD:-}" == 1 ]]; then TRAIN_ARGS+=(--candidate-head); fi
        case "${CANDIDATE_RERANK:-}" in
            1) TRAIN_ARGS+=(--candidate-rerank) ;;
            0) TRAIN_ARGS+=(--no-candidate-rerank) ;;
        esac
        if [[ -n "${CANDIDATE_HEAD_RANK:-}" ]]; then TRAIN_ARGS+=(--candidate-head-rank "$CANDIDATE_HEAD_RANK"); fi
        if [[ -n "${CANDIDATE_TOP_K:-}" ]]; then TRAIN_ARGS+=(--candidate-head-top-k "$CANDIDATE_TOP_K"); fi
        if [[ -n "${CANDIDATE_HEAD_LOSS_WEIGHT:-}" ]]; then TRAIN_ARGS+=(--candidate-head-loss-weight "$CANDIDATE_HEAD_LOSS_WEIGHT"); fi
        if [[ -n "${CANDIDATE_HEAD_CHUNK_SIZE:-}" ]]; then TRAIN_ARGS+=(--candidate-head-chunk-size "$CANDIDATE_HEAD_CHUNK_SIZE"); fi
    fi
    if [[ "$FSDP_SHARD" == 1 ]]; then TRAIN_ARGS+=(--fsdp-shard); fi
    if [[ "$ACTIVATION_CHECKPOINTING" == 1 ]]; then TRAIN_ARGS+=(--activation-checkpointing); fi
fi

# An explicit block width must match the saved architecture on resume.
if [[ -n "$LEAGLE_BLOCK_SIZE" ]]; then TRAIN_ARGS+=(--leagle-block-size "$LEAGLE_BLOCK_SIZE"); fi
# Runtime overrides also apply on resume.
if [[ -n "${MAX_ANCHORS:-}" ]]; then TRAIN_ARGS+=(--max-anchors "$MAX_ANCHORS"); fi
if [[ -n "${PROFILE_FREQ:-}" ]]; then TRAIN_ARGS+=(--profile-freq "$PROFILE_FREQ"); fi
for setting in LEAGLE_LOOP_HS_LOSS LEAGLE_SAFE_OPTIMIZATIONS LEAGLE_NUMERICAL_OPTIMIZATIONS \
    LEAGLE_CHECKPOINT_ATTN_CHUNKS LEAGLE_CHECKPOINT_LOSS_CHUNKS \
    LEAGLE_REUSE_TRAINING_KV LEAGLE_CHUNKED_LOSS LEAGLE_SPARSE_ATTENTION \
    LEAGLE_CANDIDATE_GRAD_ADDMM LEAGLE_TEACHER_CACHE LEAGLE_CACHE_FROZEN_HEAD_WEIGHTS \
    LEAGLE_CACHE_TEACHER_INDICES LEAGLE_MASKED_HEAD LEAGLE_TEACHER_CACHE_SUPERVISED \
    LEAGLE_SHARED_LOSS_NORMALIZATION LEAGLE_STREAM_MAIN_LOSS LEAGLE_CANDIDATE_BACKWARD_RECOMPUTE \
    LEAGLE_ALIGN_CANDIDATE_CHUNKS LEAGLE_SELECTIVE_CHECKPOINT LEAGLE_CACHE_ATTENTION_MASKS \
    LEAGLE_FSDP_KEEP_FORWARD_PARAMS LEAGLE_SHARE_OUTPUT_HEAD \
    LEAGLE_DDP_GRADIENT_AS_BUCKET_VIEW LEAGLE_DDP_BATCHED_GRAD_COPY; do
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
TRAIN_ARGS+=(--leagle-loop-hs-loss-weight "${LEAGLE_LOOP_HS_LOSS_WEIGHT:-0.1}")

CMD=(env ASCEND_RT_VISIBLE_DEVICES="$TRAIN_NPUS" LEAGLE_ASCEND_VECTOR_LOSS="$LEAGLE_ASCEND_VECTOR_LOSS"
    PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/hs_connectors/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
    "${PYTHON:-python}" -m torch.distributed.run --standalone --nproc_per_node "${#TRAIN_DEVICES[@]}"
    -m speculators.train "${TRAIN_ARGS[@]}")
if [[ "$DRY_RUN" == 1 ]]; then
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
fi
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/train_$(date +%Y%m%d_%H%M%S)_$$.log"
nohup "${CMD[@]}" > "$LOG_FILE" 2>&1 &
TRAIN_PID=$!
echo "$TRAIN_PID" > "$PID_FILE"
echo "Started $RUN_NAME, PID $TRAIN_PID, NPUs $TRAIN_NPUS"
echo "Log: $LOG_FILE"
echo "TensorBoard: $OUTPUT_DIR/tensorboard"
echo "Checkpoints: $OUTPUT_DIR/checkpoints (all epochs retained; best validation loss: checkpoint_best)"
echo "Stop trainer: kill $TRAIN_PID; server.sh remains running independently."
echo "Run separately from other recipes using these NPUs; check the log for startup errors."
