#!/usr/bin/env bash
# Qwen3-4B LEAGLE or DAL offline training. Run from the repository root.
set -euo pipefail

# Edit this section or override individual settings with environment variables.
MODEL="${MODEL:-../../Qwen3-4B}"
DRAFT_MODEL="${DRAFT_MODEL:-}"         # Optional trained LEAGLE weights for a new run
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
# SlimSpec defaults for new drafts. Existing weights keep their saved layout.
head_settings=(
    CANDIDATE_HEAD=1
    CANDIDATE_RERANK=0
    CANDIDATE_HEAD_RANK=""  # hidden_size // 8 (320 for Qwen3-4B)
    CANDIDATE_TOP_K=128
    CANDIDATE_HEAD_LOSS_WEIGHT=1.0
    CANDIDATE_HEAD_CHUNK_SIZE=32
)
NOISE_STD="${NOISE_STD:-0.05}"
MAX_ANCHORS="${MAX_ANCHORS:-3072}"
NUM_WORKERS="${NUM_WORKERS:-16}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"
LOG_FREQ="${LOG_FREQ:-10}"
INDEPENDENT_FUSION="${INDEPENDENT_FUSION:-0}"  # Separate fusion and norms per position
INDEPENDENT_DECODERS="${INDEPENDENT_DECODERS:-$INDEPENDENT_FUSION}"
INDEPENDENT_HEADS="${INDEPENDENT_HEADS:-}"  # Empty inherits or follows fusion for new low-rank heads
if [[ -z "${COPY_PREVIOUS_DECODER:-}" ]]; then
    COPY_PREVIOUS_DECODER=1  # DAL growth: 1 copies the last position, 0 initializes fresh weights
fi
LEAGLE_JOINT_TRAINING="${LEAGLE_JOINT_TRAINING:-0}"  # Train all existing positions together
default_name=qwen3_4b_700k_leagle_offline
if [[ "$INDEPENDENT_DECODERS" == 1 ]]; then
    default_name+="_independent"
    if [[ "$INDEPENDENT_FUSION" == 1 ]]; then default_name+="_full"; fi
    if [[ "$LEAGLE_JOINT_TRAINING" == 1 ]]; then
        default_name+="_joint"
    else
        TTT_STEPS="${TTT_STEPS:-1}"
    fi
fi
TTT_STEPS="${TTT_STEPS:-7}"
RUN_NAME="${RUN_NAME:-$default_name}"
OUTPUT_DIR="${OUTPUT_DIR:-./output/$RUN_NAME}"
RESUME="${RESUME:-0}"               # 1 restores the saved run.yaml
DRY_RUN="${DRY_RUN:-0}"             # 1 prints the command without launching
LEAGLE_FOREGROUND="${LEAGLE_FOREGROUND:-0}"  # 1 lets a stage scheduler wait for torchrun
PYTHON="${PYTHON:-python}"

# LEAGLE draft and loss settings
NUM_LAYERS="${NUM_LAYERS:-1}"
SLIDING_WINDOW="${SLIDING_WINDOW:-0}"  # New drafts: 0 = full attention, positive = window in tokens.
NUM_LOOPS="${NUM_LOOPS:-1}"
LOOP_MODE="${LOOP_MODE:-full}"
LEAGLE_LOOP_HS_LOSS="${LEAGLE_LOOP_HS_LOSS:-0}"
LEAGLE_LOOP_HS_LOSS_WEIGHT="${LEAGLE_LOOP_HS_LOSS_WEIGHT:-0.1}"

# New runs only. Resume keeps the saved sharding and activation policy.
FSDP_SHARD="${FSDP_SHARD:-0}"
ACTIVATION_CHECKPOINTING="${ACTIVATION_CHECKPOINTING:-0}"

# Set 1 to enable Ascend vector loss for eligible dense chunks, including on resume.
LEAGLE_ASCEND_VECTOR_LOSS="${LEAGLE_ASCEND_VECTOR_LOSS:-0}"
PROFILE_FREQ="${PROFILE_FREQ:-}"    # Steps between timing samples (0 disables).

# Group switches override individual flags. Explicitly set a group to an empty
# string for manual control on a new run. On resume, omit settings to inherit.
if [[ "$RESUME" == 0 ]]; then
    LEAGLE_SAFE_OPTIMIZATIONS="${LEAGLE_SAFE_OPTIMIZATIONS-1}"
    LEAGLE_NUMERICAL_OPTIMIZATIONS="${LEAGLE_NUMERICAL_OPTIMIZATIONS-1}"
    LEAGLE_ATTN_CHUNK_SIZE="${LEAGLE_ATTN_CHUNK_SIZE:-4096}"
    LEAGLE_LOSS_CHUNK_SIZE="${LEAGLE_LOSS_CHUNK_SIZE:-4096}"
    LEAGLE_ATTENTION_MASK_CACHE_MB="${LEAGLE_ATTENTION_MASK_CACHE_MB:-4096}"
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

# Keep a trained draft's output head and rank unless explicitly specified.
if [[ "$RESUME" == 0 && -z "$DRAFT_MODEL" ]]; then
    for entry in "${head_settings[@]}"; do
        key=${entry%%=*}
        if [[ -z "${!key:-}" ]]; then declare "$entry"; fi
    done
    if [[ "$INDEPENDENT_FUSION" == 1 && "$CANDIDATE_HEAD" == 1 && "$CANDIDATE_RERANK" == 0 ]]; then
        INDEPENDENT_HEADS="${INDEPENDENT_HEADS:-1}"
    fi
fi
CANDIDATE_HEAD_TRAIN_STRIDE="${CANDIDATE_HEAD_TRAIN_STRIDE:-}"
LEAGLE_CANDIDATE_GRAD_ADDMM="${LEAGLE_CANDIDATE_GRAD_ADDMM:-}"
LEAGLE_CANDIDATE_BACKWARD_RECOMPUTE="${LEAGLE_CANDIDATE_BACKWARD_RECOMPUTE:-}"
LEAGLE_ALIGN_CANDIDATE_CHUNKS="${LEAGLE_ALIGN_CANDIDATE_CHUNKS:-}"

fail() { echo "$*" >&2; exit 2; }
(( $# == 0 )) || fail "Use environment variables, e.g. SEQ_LENGTH=8192 bash $0"
[[ "$RESUME" =~ ^[01]$ && "$DRY_RUN" =~ ^[01]$ ]] || fail "RESUME and DRY_RUN must be 0 or 1."
[[ "$SLIDING_WINDOW" =~ ^(0|[1-9][0-9]*)$ ]] || fail 'SLIDING_WINDOW must be 0 or a positive integer.'
if [[ "$SLIDING_WINDOW" != 0 && ( "$RESUME" == 1 || -n "$DRAFT_MODEL" ) ]]; then
    echo 'Ignoring SLIDING_WINDOW for an existing draft. Using saved attention settings.' >&2
fi
[[ "$LEAGLE_FOREGROUND" =~ ^[01]$ ]] || fail "LEAGLE_FOREGROUND must be 0 or 1."
[[ "$INDEPENDENT_FUSION" =~ ^[01]$ ]] || fail "INDEPENDENT_FUSION must be 0 or 1."
[[ "$INDEPENDENT_DECODERS" =~ ^[01]$ ]] || fail "INDEPENDENT_DECODERS must be 0 or 1."
[[ "$INDEPENDENT_FUSION" == 0 || "$INDEPENDENT_DECODERS" == 1 ]] ||
    fail "INDEPENDENT_FUSION=1 requires INDEPENDENT_DECODERS=1."
[[ "$INDEPENDENT_HEADS" =~ ^[01]?$ ]] || fail "INDEPENDENT_HEADS must be empty, 0 or 1."
if [[ "$INDEPENDENT_HEADS" == 1 ]]; then
    [[ "$INDEPENDENT_DECODERS" == 1 ]] || fail "INDEPENDENT_HEADS=1 requires INDEPENDENT_DECODERS=1."
    [[ "${CANDIDATE_HEAD:-1}" == 1 && "${CANDIDATE_RERANK:-0}" == 0 ]] ||
        fail "INDEPENDENT_HEADS=1 requires CANDIDATE_HEAD=1 and CANDIDATE_RERANK=0."
fi
[[ "$COPY_PREVIOUS_DECODER" =~ ^[01]$ ]] || fail "COPY_PREVIOUS_DECODER must be 0 or 1."
[[ "$LEAGLE_JOINT_TRAINING" =~ ^[01]$ ]] || fail "LEAGLE_JOINT_TRAINING must be 0 or 1."
[[ "$LEAGLE_JOINT_TRAINING" == 0 || "$INDEPENDENT_DECODERS" == 1 ]] ||
    fail "LEAGLE_JOINT_TRAINING=1 requires independent decoders."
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
    [[ "$TTT_STEPS" =~ ^[1-9][0-9]*$ ]] || fail "TTT_STEPS must be a positive integer."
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
        --ttt-steps "$TTT_STEPS" --ttt-step-loss-decay 1.0
        --leagle-loop-hs-loss-weight "$LEAGLE_LOOP_HS_LOSS_WEIGHT"
    )
    if [[ "$INDEPENDENT_DECODERS" == 1 ]]; then
        if [[ "$LEAGLE_JOINT_TRAINING" == 1 ]]; then
            [[ -n "$DRAFT_MODEL" ]] || fail "LEAGLE_JOINT_TRAINING=1 requires DRAFT_MODEL."
            [[ "$TTT_STEPS" != 1 ]] || fail "Joint training requires TTT_STEPS greater than 1."
            args+=(--leagle-joint-training)
        fi
        [[ "$TTT_STEPS" == 1 || -n "$DRAFT_MODEL" ]] ||
            fail "Start independent decoders at TTT_STEPS=1 or supply the previous stage as DRAFT_MODEL."
        if [[ "$TTT_STEPS" != 1 && "$COPY_PREVIOUS_DECODER" == 0 ]]; then
            args+=(--no-copy-previous-decoder)
        fi
        [[ "${LEAGLE_BLOCK_SIZE:-1}" == 1 ]] || fail "Independent decoders require LEAGLE_BLOCK_SIZE=1."
        [[ "${CANDIDATE_HEAD:-}" == 0 || "${CANDIDATE_RERANK:-0}" == 0 ]] ||
            fail "Independent decoders with a low-rank head require CANDIDATE_RERANK=0."
        if [[ "${CANDIDATE_HEAD:-}" == 1 ]]; then CANDIDATE_RERANK=0; fi
        [[ "$LEAGLE_LOOP_HS_LOSS" == 0 ]] || fail "Independent decoders require LEAGLE_LOOP_HS_LOSS=0."
        args+=(--independent-decoders)
        if [[ "$INDEPENDENT_FUSION" == 1 ]]; then
            args+=(--independent-fusion)
        elif [[ -n "$DRAFT_MODEL" ]]; then
            args+=(--no-independent-fusion)
        fi
    elif [[ -n "$DRAFT_MODEL" ]]; then
        # Detect an incompatible source before training the first shared stage.
        args+=(--no-independent-decoders)
    fi
    if [[ -n "$DRAFT_MODEL" ]]; then
        # A config-only directory would silently initialize a fresh draft.
        if [[ "$DRY_RUN" == 0 ]]; then
            [[ -s "$DRAFT_MODEL/config.json" && ( -s "$DRAFT_MODEL/model.safetensors" ||
                -s "$DRAFT_MODEL/model.safetensors.index.json" ) ]] ||
                fail "Expected a trained LEAGLE checkpoint in DRAFT_MODEL=$DRAFT_MODEL."
        fi
        args+=(--from-pretrained "$DRAFT_MODEL")
    else
        [[ "$NUM_LAYERS" =~ ^[1-9][0-9]*$ ]] || fail "NUM_LAYERS must be a positive integer."
        args+=(--num-layers "$NUM_LAYERS" --num-loops "$NUM_LOOPS" --loop-mode "$LOOP_MODE"
            --draft-arch qwen3 --draft-vocab-size 151936 --token-freq-path "$DATA_PATH/token_freq.pt"
            --no-norm-before-fc --norm-output --no-embed-requires-grad)
        if [[ "$SLIDING_WINDOW" == 0 ]]; then
            args+=(--full-attention-indices)
            for ((i=0; i<NUM_LAYERS; i++)); do args+=("$i"); done
        else
            args+=(--sliding-window "$SLIDING_WINDOW")
        fi
    fi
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
    add_switches "" FSDP_SHARD ACTIVATION_CHECKPOINTING LEAGLE_LOOP_HS_LOSS CANDIDATE_HEAD INDEPENDENT_HEADS
    if [[ "${CANDIDATE_HEAD:-}" != 0 ]]; then
        add_switches "" CANDIDATE_RERANK
        if [[ -n "${CANDIDATE_HEAD_RANK:-}" ]]; then args+=(--candidate-head-rank "$CANDIDATE_HEAD_RANK"); fi
        if [[ -n "${CANDIDATE_TOP_K:-}" ]]; then args+=(--candidate-head-top-k "$CANDIDATE_TOP_K"); fi
        if [[ -n "${CANDIDATE_HEAD_LOSS_WEIGHT:-}" ]]; then args+=(--candidate-head-loss-weight "$CANDIDATE_HEAD_LOSS_WEIGHT"); fi
        if [[ -n "${CANDIDATE_HEAD_CHUNK_SIZE:-}" ]]; then args+=(--candidate-head-chunk-size "$CANDIDATE_HEAD_CHUNK_SIZE"); fi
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
    result="$("$PYTHON" - "$RESAMPLED_DIR" "$SPECZIP_CACHE" "$MAX_SAMPLES" \
        "$INDEPENDENT_DECODERS" "$INDEPENDENT_FUSION" "$INDEPENDENT_HEADS" "$LEAGLE_JOINT_TRAINING" "${args[@]}" <<'PY'
import sys
from pathlib import Path

from speculators.data_generation.offline import validate_training_cache
from speculators.train.config import TrainConfig

bundle, cache, limit, independent, fusion, heads, joint, *args = sys.argv[1:]
cfg = TrainConfig.resolve(args).flatten()
if cfg["speculator_type"] != "leagle":
    sys.exit("Expected a leagle checkpoint. Check OUTPUT_DIR.")
if cfg["independent_decoders"] != (independent == "1"):
    sys.exit("INDEPENDENT_DECODERS conflicts with the saved run.")
if cfg["independent_fusion"] != (fusion == "1"):
    sys.exit("INDEPENDENT_FUSION conflicts with the saved run.")
if heads and cfg["independent_heads"] != (heads == "1"):
    sys.exit("INDEPENDENT_HEADS conflicts with the saved run.")
if cfg["leagle_joint_training"] != (joint == "1"):
    sys.exit("LEAGLE_JOINT_TRAINING conflicts with the saved run.")
if cache and Path(cache).resolve() != Path(cfg.get("hidden_states_path") or "").resolve():
    sys.exit("SPECZIP_CACHE conflicts with the saved run.")
if limit and int(limit) != cfg["max_samples"]:
    sys.exit("MAX_SAMPLES conflicts with the saved train/validation split.")
data = Path(cfg["data_path"])
if not cfg.get("from_pretrained") and not (data / "token_freq.pt").is_file():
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
if [[ "$LEAGLE_FOREGROUND" == 1 ]]; then
    echo "$$" > "$pid_file"
    echo "Log: $log_file"
    echo "Stop trainer: kill $$"
    exec "${cmd[@]}" > "$log_file" 2>&1
fi
nohup "${cmd[@]}" > "$log_file" 2>&1 &
pid=$!
echo "$pid" > "$pid_file"
if [[ "$INDEPENDENT_DECODERS" == 1 ]]; then variant=DAL; else variant=LEAGLE; fi
echo "Started offline $variant, PID $pid, NPUs $TRAIN_NPUS"
echo "Log: $log_file"
echo "Checkpoints: $checkpoints"
echo "Stop trainer: kill $pid"
