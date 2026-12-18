#!/usr/bin/env bash
# Qwen3-4B LEAGLE offline training. Run from the repository root.
set -euo pipefail

# Edit this section or override individual settings with environment variables.
MODEL="${MODEL:-../../Qwen3-4B}"
DATA_PATH="${DATA_PATH:-../../datasets/open_perfectblend_qwen3_4b_700k}"
SPECZIP_CACHE="${SPECZIP_CACHE:-}"   # Empty selects ./zipped_hs/qwen3_4b_700k
RESAMPLED_DIR="${RESAMPLED_DIR:-}"   # Alternative to SPECZIP_CACHE
MAX_SAMPLES="${MAX_SAMPLES:-}"       # Empty selects all rows
SEQ_LENGTH="${SEQ_LENGTH:-auto}"     # auto = 3072, extended for long resampled rows
TRAIN_DATA_RATIO="${TRAIN_DATA_RATIO:-0.9}"
TRAIN_NPUS="${TRAIN_NPUS:-0,1,2,3,4,5,6,7}"
EPOCHS="${EPOCHS:-5}"
LR="${LR:-6e-4}"
SEED="${SEED:-42}"
NOISE_STD="${NOISE_STD:-0.05}"
MAX_ANCHORS="${MAX_ANCHORS:-512}"
NUM_WORKERS="${NUM_WORKERS:-4}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"
LOG_FREQ="${LOG_FREQ:-10}"
RUN_NAME="${RUN_NAME:-qwen3_4b_700k_leagle_offline}"
OUTPUT_DIR="${OUTPUT_DIR:-./output/$RUN_NAME}"
RESUME="${RESUME:-0}"               # 1 restores the saved run.yaml
DRY_RUN="${DRY_RUN:-0}"             # 1 prints the command without launching
PYTHON="${PYTHON:-python}"

# LEAGLE draft and loss settings
NUM_LAYERS="${NUM_LAYERS:-1}"
NUM_LOOPS="${NUM_LOOPS:-1}"
LOOP_MODE="${LOOP_MODE:-full}"
TTT_STEPS="${TTT_STEPS:-7}"
LEAGLE_LOOP_HS_LOSS="${LEAGLE_LOOP_HS_LOSS:-0}"
LEAGLE_LOOP_HS_LOSS_WEIGHT="${LEAGLE_LOOP_HS_LOSS_WEIGHT:-0.1}"

# New runs only. Resume keeps the saved sharding and activation policy.
FSDP_SHARD="${FSDP_SHARD:-0}"
ACTIVATION_CHECKPOINTING="${ACTIVATION_CHECKPOINTING:-0}"

# Enabled for eligible dense loss chunks, including on resume. Set 0 to opt out.
LEAGLE_ASCEND_VECTOR_LOSS="${LEAGLE_ASCEND_VECTOR_LOSS:-1}"
PROFILE_FREQ="${PROFILE_FREQ:-}"    # Steps between timing samples (0 disables).

# Group switches override individual flags. Explicitly set a group to an empty
# string for manual control on a new run. On resume, omit settings to inherit.
if [[ "$RESUME" == 0 ]]; then
    LEAGLE_SAFE_OPTIMIZATIONS="${LEAGLE_SAFE_OPTIMIZATIONS-1}"
    LEAGLE_NUMERICAL_OPTIMIZATIONS="${LEAGLE_NUMERICAL_OPTIMIZATIONS-1}"
    LEAGLE_ATTN_CHUNK_SIZE="${LEAGLE_ATTN_CHUNK_SIZE:-2048}"
    LEAGLE_LOSS_CHUNK_SIZE="${LEAGLE_LOSS_CHUNK_SIZE:-2048}"
    LEAGLE_ATTENTION_MASK_CACHE_MB="${LEAGLE_ATTENTION_MASK_CACHE_MB:-2048}"
    LEAGLE_TEACHER_CACHE_MB="${LEAGLE_TEACHER_CACHE_MB:-4096}"
fi

# Independent recomputation switches and DDP bucket size.
LEAGLE_CHECKPOINT_ATTN_CHUNKS="${LEAGLE_CHECKPOINT_ATTN_CHUNKS:-}"
LEAGLE_CHECKPOINT_LOSS_CHUNKS="${LEAGLE_CHECKPOINT_LOSS_CHUNKS:-}"
LEAGLE_DDP_BUCKET_CAP_MB="${LEAGLE_DDP_BUCKET_CAP_MB:-}"

# Safe group. Blank inherits, 0 disables, 1 enables.
LEAGLE_TEACHER_CACHE="${LEAGLE_TEACHER_CACHE:-}"
LEAGLE_TEACHER_CACHE_SUPERVISED="${LEAGLE_TEACHER_CACHE_SUPERVISED:-}"
LEAGLE_CACHE_FROZEN_HEAD_WEIGHTS="${LEAGLE_CACHE_FROZEN_HEAD_WEIGHTS:-}"
LEAGLE_CACHE_TEACHER_INDICES="${LEAGLE_CACHE_TEACHER_INDICES:-}"
LEAGLE_SELECTIVE_CHECKPOINT="${LEAGLE_SELECTIVE_CHECKPOINT:-}"
LEAGLE_CACHE_ATTENTION_MASKS="${LEAGLE_CACHE_ATTENTION_MASKS:-}"
LEAGLE_FSDP_KEEP_FORWARD_PARAMS="${LEAGLE_FSDP_KEEP_FORWARD_PARAMS:-}"
LEAGLE_SHARE_OUTPUT_HEAD="${LEAGLE_SHARE_OUTPUT_HEAD:-}"
LEAGLE_DDP_GRADIENT_AS_BUCKET_VIEW="${LEAGLE_DDP_GRADIENT_AS_BUCKET_VIEW:-}"

# Numerical group.
LEAGLE_REUSE_TRAINING_KV="${LEAGLE_REUSE_TRAINING_KV:-}"
LEAGLE_CHUNKED_LOSS="${LEAGLE_CHUNKED_LOSS:-}"
LEAGLE_SPARSE_ATTENTION="${LEAGLE_SPARSE_ATTENTION:-}"
LEAGLE_MASKED_HEAD="${LEAGLE_MASKED_HEAD:-}"
LEAGLE_SHARED_LOSS_NORMALIZATION="${LEAGLE_SHARED_LOSS_NORMALIZATION:-}"
LEAGLE_STREAM_MAIN_LOSS="${LEAGLE_STREAM_MAIN_LOSS:-}"
LEAGLE_DDP_BATCHED_GRAD_COPY="${LEAGLE_DDP_BATCHED_GRAD_COPY:-}"

# Optional candidate head. The last three switches belong to the numerical group.
CANDIDATE_HEAD="${CANDIDATE_HEAD:-0}"
CANDIDATE_RERANK="${CANDIDATE_RERANK:-1}"
CANDIDATE_HEAD_RANK="${CANDIDATE_HEAD_RANK:-256}"
CANDIDATE_TOP_K="${CANDIDATE_TOP_K:-128}"
CANDIDATE_HEAD_LOSS_WEIGHT="${CANDIDATE_HEAD_LOSS_WEIGHT:-1.0}"
CANDIDATE_HEAD_CHUNK_SIZE="${CANDIDATE_HEAD_CHUNK_SIZE:-32}"
CANDIDATE_HEAD_TRAIN_STRIDE="${CANDIDATE_HEAD_TRAIN_STRIDE:-}"
LEAGLE_CANDIDATE_GRAD_ADDMM="${LEAGLE_CANDIDATE_GRAD_ADDMM:-}"
LEAGLE_CANDIDATE_BACKWARD_RECOMPUTE="${LEAGLE_CANDIDATE_BACKWARD_RECOMPUTE:-}"
LEAGLE_ALIGN_CANDIDATE_CHUNKS="${LEAGLE_ALIGN_CANDIDATE_CHUNKS:-}"

fail() { echo "$*" >&2; exit 2; }
(( $# == 0 )) || fail "Use environment variables, e.g. SEQ_LENGTH=8192 bash $0"
[[ "$RESUME" =~ ^[01]$ && "$DRY_RUN" =~ ^[01]$ ]] || fail "RESUME and DRY_RUN must be 0 or 1."
[[ "$LEAGLE_ASCEND_VECTOR_LOSS" =~ ^[01]$ ]] || fail "LEAGLE_ASCEND_VECTOR_LOSS must be 0 or 1."
[[ "$TRAIN_NPUS" =~ ^[0-9]+(,[0-9]+)*$ ]] || fail "TRAIN_NPUS must list device IDs."
if [[ -n "$MAX_SAMPLES" && ! "$MAX_SAMPLES" =~ ^([2-9]|[1-9][0-9]+)$ ]]; then
    fail "MAX_SAMPLES must be an integer >= 2 for a train/validation split."
fi
IFS=',' read -r -a devices <<< "$TRAIN_NPUS"
declare -A seen=()
for device in "${devices[@]}"; do
    [[ -z "${seen[$device]:-}" ]] || fail "Duplicate device $device in TRAIN_NPUS."
    seen[$device]=1
done

checkpoints="$OUTPUT_DIR/checkpoints"
logs="$OUTPUT_DIR/logs"
pid_file="$logs/train.pid"
if [[ "$RESUME" == 1 ]]; then
    args=(--config "$checkpoints/run.yaml" --resume-from-checkpoint)
else
    [[ "$SEQ_LENGTH" == auto || "$SEQ_LENGTH" =~ ^[1-9][0-9]*$ ]] ||
        fail "SEQ_LENGTH must be auto or a positive integer."
    backend=speczip
    cache="${SPECZIP_CACHE:-./zipped_hs/qwen3_4b_700k}"
    if [[ -n "$RESAMPLED_DIR" ]]; then
        [[ -z "$SPECZIP_CACHE" ]] || fail "Set only one of RESAMPLED_DIR and SPECZIP_CACHE."
        DATA_PATH="${RESAMPLED_DIR%/}/data"
        cache="${RESAMPLED_DIR%/}/hidden_states"
        [[ -f "$cache/speczip.safetensors" ]] || backend=file
    fi
    [[ "$NUM_LAYERS" =~ ^[1-9][0-9]*$ ]] || fail "NUM_LAYERS must be a positive integer."
    FULL_ATTENTION_INDICES=()
    for ((i=0; i<NUM_LAYERS; i++)); do FULL_ATTENTION_INDICES+=("$i"); done
    args=(
        --speculator-type leagle --no-resume-from-checkpoint
        --verifier-name-or-path "$MODEL" --data-path "$DATA_PATH"
        --hidden-states-backend "$backend" --hidden-states-path "$cache"
        --target-layer-ids 1 9 17 25 33 --draft-attn-impl sdpa
        --epochs "$EPOCHS" --seed "$SEED" --run-name "$RUN_NAME" --logger tensorboard
        --train-data-ratio "$TRAIN_DATA_RATIO"
        --num-workers "$NUM_WORKERS" --prefetch-factor "$PREFETCH_FACTOR"
        --hidden-states-dtype bfloat16 --noise-std "$NOISE_STD" --max-anchors "$MAX_ANCHORS"
        --loss-implementation legacy --loss-fn '{"ce": 0.1, "tv": 0.9}'
        --optimizer adamw --lr "$LR" --weight-decay 0.0
        --scheduler-type cosine --scheduler-warmup-ratio 0.04
        --training-recipe upstream --log-freq "$LOG_FREQ"
        --num-layers "$NUM_LAYERS" --num-loops "$NUM_LOOPS" --loop-mode "$LOOP_MODE"
        --full-attention-indices "${FULL_ATTENTION_INDICES[@]}" --draft-arch qwen3
        --draft-vocab-size 151936 --token-freq-path "$DATA_PATH/token_freq.pt"
        --no-norm-before-fc --norm-output --no-embed-requires-grad
        --ttt-steps "$TTT_STEPS" --ttt-step-loss-decay 1.0
        --leagle-loop-hs-loss-weight "$LEAGLE_LOOP_HS_LOSS_WEIGHT"
    )
    if [[ -n "$MAX_SAMPLES" ]]; then args+=(--max-samples "$MAX_SAMPLES"); fi
    if [[ "$SEQ_LENGTH" != auto ]]; then args+=(--total-seq-len "$SEQ_LENGTH"); fi
fi

add_switches() {
    local group="$1" setting flag
    shift
    for setting in "$@"; do
        [[ -n "${!setting:-}" ]] || continue
        flag="${setting,,}"
        flag="${flag//_/-}"
        case "${!setting}" in
            0) args+=("--no-$flag") ;;
            1) args+=("--$flag") ;;
            *) fail "$setting must be empty, 0 or 1." ;;
        esac
        if [[ -n "$group" && -n "${!group:-}" ]]; then
            echo "Warning: $group takes precedence over $setting." >&2
        fi
    done
}

if [[ "$RESUME" == 0 ]]; then
    add_switches "" FSDP_SHARD ACTIVATION_CHECKPOINTING LEAGLE_LOOP_HS_LOSS CANDIDATE_HEAD
    if [[ "$CANDIDATE_HEAD" == 1 ]]; then
        add_switches "" CANDIDATE_RERANK
        args+=(--candidate-head-rank "$CANDIDATE_HEAD_RANK" --candidate-head-top-k "$CANDIDATE_TOP_K"
               --candidate-head-loss-weight "$CANDIDATE_HEAD_LOSS_WEIGHT"
               --candidate-head-chunk-size "$CANDIDATE_HEAD_CHUNK_SIZE")
    fi
fi
add_switches "" LEAGLE_SAFE_OPTIMIZATIONS LEAGLE_NUMERICAL_OPTIMIZATIONS \
    LEAGLE_CHECKPOINT_ATTN_CHUNKS LEAGLE_CHECKPOINT_LOSS_CHUNKS
add_switches LEAGLE_SAFE_OPTIMIZATIONS \
    LEAGLE_TEACHER_CACHE LEAGLE_TEACHER_CACHE_SUPERVISED LEAGLE_CACHE_FROZEN_HEAD_WEIGHTS \
    LEAGLE_CACHE_TEACHER_INDICES LEAGLE_SELECTIVE_CHECKPOINT LEAGLE_CACHE_ATTENTION_MASKS \
    LEAGLE_FSDP_KEEP_FORWARD_PARAMS LEAGLE_SHARE_OUTPUT_HEAD LEAGLE_DDP_GRADIENT_AS_BUCKET_VIEW
add_switches LEAGLE_NUMERICAL_OPTIMIZATIONS \
    LEAGLE_REUSE_TRAINING_KV LEAGLE_CHUNKED_LOSS LEAGLE_SPARSE_ATTENTION \
    LEAGLE_MASKED_HEAD LEAGLE_SHARED_LOSS_NORMALIZATION LEAGLE_STREAM_MAIN_LOSS \
    LEAGLE_DDP_BATCHED_GRAD_COPY LEAGLE_CANDIDATE_GRAD_ADDMM \
    LEAGLE_CANDIDATE_BACKWARD_RECOMPUTE LEAGLE_ALIGN_CANDIDATE_CHUNKS
for setting in LEAGLE_ATTN_CHUNK_SIZE LEAGLE_LOSS_CHUNK_SIZE LEAGLE_ATTENTION_MASK_CACHE_MB \
    LEAGLE_TEACHER_CACHE_MB LEAGLE_DDP_BUCKET_CAP_MB CANDIDATE_HEAD_TRAIN_STRIDE PROFILE_FREQ; do
    value="${!setting:-}"
    [[ -n "$value" ]] || continue
    if [[ "$setting" != PROFILE_FREQ || "$value" != 0 ]]; then
        [[ "$value" =~ ^[1-9][0-9]*$ ]] || fail "$setting must be a positive integer."
    fi
    flag="${setting,,}"
    args+=("--${flag//_/-}" "$value")
done
args+=(--on-missing raise --save-path "$checkpoints" --log-dir "$OUTPUT_DIR/tensorboard")

# Ascend training environment
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/hs_connectors/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=2 ACLNN_CACHE_LIMIT=100000 NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"

longest=0
if [[ "$DRY_RUN" == 0 ]]; then
    if [[ -f "$pid_file" ]]; then
        read -r previous_pid < "$pid_file" || true
        if [[ "$previous_pid" =~ ^[0-9]+$ ]] && kill -0 "$previous_pid" 2>/dev/null; then
            fail "Trainer $previous_pid is still running in $OUTPUT_DIR."
        fi
    fi
    if [[ "$RESUME" == 1 ]]; then
        [[ -f "$checkpoints/run.yaml" ]] || fail "Missing $checkpoints/run.yaml for RESUME=1."
        if ! compgen -G "$checkpoints/*/training_state.json" >/dev/null &&
           ! compgen -G "$checkpoints/.previous-*/training_state.json" >/dev/null; then
            fail "No saved training progress in $checkpoints."
        fi
    elif [[ -e "$checkpoints" || -e "$pid_file" ]]; then
        fail "Run directory already used: $OUTPUT_DIR. Set RESUME=1 or choose a new OUTPUT_DIR."
    fi

    # Verify the resolved checkpoint and local cache before allocating NPUs.
    result="$("$PYTHON" - "$RESAMPLED_DIR" "$SPECZIP_CACHE" "$MAX_SAMPLES" "${args[@]}" <<'PY'
import sys
from pathlib import Path

from speculators.data_generation.offline import validate_training_cache
from speculators.train.config import TrainConfig

bundle, cache, limit, *args = sys.argv[1:]
cfg = TrainConfig.resolve(args).flatten()
if cfg["speculator_type"] != "leagle":
    sys.exit("Expected a leagle checkpoint. Check OUTPUT_DIR.")
if cache and Path(cache).resolve() != Path(cfg.get("hidden_states_path") or "").resolve():
    sys.exit("SPECZIP_CACHE conflicts with the saved run.")
if limit and int(limit) != cfg["max_samples"]:
    sys.exit("MAX_SAMPLES conflicts with the saved train/validation split.")
data = Path(cfg["data_path"])
if not (data / "token_freq.pt").is_file():
    if not all((data / f"{name}-151936.npy").is_file() for name in ("d2t", "t2d")):
        sys.exit(f"Missing token_freq.pt or paired full vocabulary mappings in {data}.")
try:
    count, split, longest = validate_training_cache(cfg, resampled_dir=bundle)
except ValueError as exc:
    sys.exit(str(exc))
if ("--config" in args or "--total-seq-len" in args) and cfg["total_seq_len"] < longest:
    print(f"Warning: SEQ_LENGTH={cfg['total_seq_len']} truncates long rows. "
          f"Full dataset maximum is {longest} tokens.", file=sys.stderr)
print(longest, f"{cfg['hidden_states_backend']} cache {cfg['hidden_states_path']} "
               f"covers {count} rows ({split} train, {count - split} validation).")
PY
)"
    read -r longest summary <<< "${result##*$'\n'}"
    echo "$summary"
elif [[ "$RESUME" == 0 && "$SEQ_LENGTH" == auto && -n "$RESAMPLED_DIR" && -f "$RESAMPLED_DIR/ready.json" ]]; then
    longest="$("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["max_seq_len"])' "$RESAMPLED_DIR/ready.json")"
fi
if [[ "$RESUME" == 0 && "$SEQ_LENGTH" == auto ]]; then
    [[ "$longest" =~ ^[0-9]+$ ]] || fail "Invalid maximum sequence length."
    SEQ_LENGTH=$((longest > 3072 ? (longest + 127) / 128 * 128 : 3072))
    args+=(--total-seq-len "$SEQ_LENGTH")
fi

cmd=(env ASCEND_RT_VISIBLE_DEVICES="$TRAIN_NPUS" LEAGLE_ASCEND_VECTOR_LOSS="$LEAGLE_ASCEND_VECTOR_LOSS"
     "$PYTHON" -m torch.distributed.run
     --standalone --nproc_per_node "${#devices[@]}" -m speculators.train "${args[@]}")
if [[ "$DRY_RUN" == 1 ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi
mkdir -p "$logs"
log_file="$logs/train_$(date +%Y%m%d_%H%M%S)_$$.log"
nohup "${cmd[@]}" > "$log_file" 2>&1 &
pid=$!
echo "$pid" > "$pid_file"
echo "Started offline leagle, PID $pid, NPUs $TRAIN_NPUS"
echo "Log: $log_file"
echo "Checkpoints: $checkpoints"
echo "Stop trainer: kill $pid"
