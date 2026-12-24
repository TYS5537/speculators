#!/usr/bin/env bash
# Run the offline LEAGLE recipe sequentially. TTT changes, decoder width stays 1.
set -euo pipefail

# TTT schedule and output. Environment variables override the defaults below.
TTT_EPOCHS="${TTT_EPOCHS:-${EPOCHS:-1}}"  # One count or seven, e.g. 1,1,1,1,1,1,3
JOINT_EPOCHS="${JOINT_EPOCHS:-0}"         # 1 adds a final joint epoch at TTT=7
# New runs default to independent decoders, fusion and low-rank heads.
# Set INDEPENDENT_DECODERS=0 for the shared recipe, or 1 alone for decoder-only.
fusion_default=1
if [[ -n "${INDEPENDENT_DECODERS:-}" ]]; then fusion_default=0; fi
export INDEPENDENT_FUSION="${INDEPENDENT_FUSION:-$fusion_default}"
export INDEPENDENT_DECODERS="${INDEPENDENT_DECODERS:-$INDEPENDENT_FUSION}"
export INDEPENDENT_HEADS="${INDEPENDENT_HEADS:-}"  # Empty inherits or follows fusion for new low-rank heads
default_name=qwen3_4b_700k_leagle_ttt1_7
if [[ "$INDEPENDENT_DECODERS" == 1 ]]; then default_name+="_independent"; fi
if [[ "$INDEPENDENT_FUSION" == 1 ]]; then default_name+="_full"; fi
RUN_NAME="${RUN_NAME:-$default_name}"
OUTPUT_DIR="${OUTPUT_DIR:-./output/$RUN_NAME}"
DRY_RUN="${DRY_RUN:-0}"
RESUME="${RESUME:-0}"
export PYTHON="${PYTHON:-python}"

# Model, dataset and offline hidden states
export MODEL="${MODEL:-../../Qwen3-4B}"
DRAFT_MODEL="${DRAFT_MODEL:-}"       # Optional initializer for TTT=1
export DATA_PATH="${DATA_PATH:-../../datasets/open_perfectblend_qwen3_4b_700k}"
export SPECZIP_CACHE="${SPECZIP_CACHE:-}"   # Empty uses ./zipped_hs/qwen3_4b_700k
export RESAMPLED_DIR="${RESAMPLED_DIR:-}"   # Alternative to SPECZIP_CACHE
export MAX_SAMPLES="${MAX_SAMPLES:-}"       # Empty selects all rows
export SEQ_LENGTH="${SEQ_LENGTH:-auto}"     # 3072, extended for long resampled rows
export TRAIN_DATA_RATIO="${TRAIN_DATA_RATIO:-0.9}"

# Devices, CPU decompression and logging
export TRAIN_NPUS="${TRAIN_NPUS:-0,1,2,3,4,5,6,7}"
export NUM_WORKERS="${NUM_WORKERS:-16}"
export PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"
export LOG_FREQ="${LOG_FREQ:-10}"
export PROFILE_FREQ="${PROFILE_FREQ:-}"
export LEAGLE_ASCEND_VECTOR_LOSS="${LEAGLE_ASCEND_VECTOR_LOSS:-0}"

# Training settings for new stages. Joint training uses the saved TTT=7 base LR.
LR="${LR:-6e-4}"
export SEED="${SEED:-42}"
export MAX_ANCHORS="${MAX_ANCHORS:-3072}"
export NOISE_STD="${NOISE_STD:-0.05}"
export NUM_LAYERS="${NUM_LAYERS:-1}"
export NUM_LOOPS="${NUM_LOOPS:-1}"
export LOOP_MODE="${LOOP_MODE:-full}"
export LEAGLE_LOOP_HS_LOSS="${LEAGLE_LOOP_HS_LOSS:-0}"
export LEAGLE_LOOP_HS_LOSS_WEIGHT="${LEAGLE_LOOP_HS_LOSS_WEIGHT:-0.1}"
export FSDP_SHARD="${FSDP_SHARD:-0}"
export ACTIVATION_CHECKPOINTING="${ACTIVATION_CHECKPOINTING:-0}"

# Leave an existing model's head layout untouched unless explicitly requested.
initial_head="${CANDIDATE_HEAD:-1}"
initial_rerank="${CANDIDATE_RERANK:-0}"
if [[ -z "$INDEPENDENT_HEADS" && -z "$DRAFT_MODEL" && ! -e "$OUTPUT_DIR/ttt_1/checkpoints" ]]; then
    INDEPENDENT_HEADS=0
    if [[ "$INDEPENDENT_FUSION" == 1 && "$initial_head" == 1 && "$initial_rerank" == 0 ]]; then
        INDEPENDENT_HEADS=1
    fi
fi

# Each stage runs in its own process so defaults never leak to the next stage.
launch_stage() {
    # Only create the output head from scratch. Later stages inherit the weights and rank.
    if [[ "$RESUME" == 0 && -z "$DRAFT_MODEL" ]]; then
        export CANDIDATE_HEAD="$initial_head"
        export CANDIDATE_RERANK="$initial_rerank"
        export CANDIDATE_HEAD_RANK="${CANDIDATE_HEAD_RANK:-320}"
        export CANDIDATE_TOP_K="${CANDIDATE_TOP_K:-128}"
        export CANDIDATE_HEAD_LOSS_WEIGHT="${CANDIDATE_HEAD_LOSS_WEIGHT:-1.0}"
        export CANDIDATE_HEAD_CHUNK_SIZE="${CANDIDATE_HEAD_CHUNK_SIZE:-32}"
    fi

    # Keep saved settings on resume. An empty group switch allows individual overrides.
    if [[ "$RESUME" == 0 ]]; then
        export LEAGLE_SAFE_OPTIMIZATIONS="${LEAGLE_SAFE_OPTIMIZATIONS-1}"
        export LEAGLE_NUMERICAL_OPTIMIZATIONS="${LEAGLE_NUMERICAL_OPTIMIZATIONS-1}"
        export LEAGLE_ATTN_CHUNK_SIZE="${LEAGLE_ATTN_CHUNK_SIZE:-4096}"
        export LEAGLE_LOSS_CHUNK_SIZE="${LEAGLE_LOSS_CHUNK_SIZE:-4096}"
        export LEAGLE_ATTENTION_MASK_CACHE_MB="${LEAGLE_ATTENTION_MASK_CACHE_MB:-4096}"
        export LEAGLE_TEACHER_CACHE_MB="${LEAGLE_TEACHER_CACHE_MB:-4096}"
        export LEAGLE_CHECKPOINT_ATTN_CHUNKS="${LEAGLE_CHECKPOINT_ATTN_CHUNKS:-}"
        export LEAGLE_CHECKPOINT_LOSS_CHUNKS="${LEAGLE_CHECKPOINT_LOSS_CHUNKS:-}"
        export LEAGLE_DDP_BUCKET_CAP_MB="${LEAGLE_DDP_BUCKET_CAP_MB:-}"
    fi
    exec bash "$here/train_leagle.sh"
}

# Schedule validation and checkpoint handoff
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
export PYTHONPATH="$root/src:$root/hs_connectors/src:$root${PYTHONPATH:+:$PYTHONPATH}"

fail() { echo "$*" >&2; exit 2; }
(( $# == 0 )) || fail "Use environment variables, e.g. TTT_EPOCHS=1,1,1,1,1,1,3 bash $0"
[[ "$RESUME" =~ ^[01]$ && "$DRY_RUN" =~ ^[01]$ ]] || fail "RESUME and DRY_RUN must be 0 or 1."
[[ "$INDEPENDENT_FUSION" =~ ^[01]$ ]] || fail "INDEPENDENT_FUSION must be 0 or 1."
[[ "$INDEPENDENT_DECODERS" =~ ^[01]$ ]] || fail "INDEPENDENT_DECODERS must be 0 or 1."
[[ "$INDEPENDENT_FUSION" == 0 || "$INDEPENDENT_DECODERS" == 1 ]] ||
    fail "INDEPENDENT_FUSION=1 requires INDEPENDENT_DECODERS=1."
[[ "$INDEPENDENT_HEADS" =~ ^[01]?$ ]] || fail "INDEPENDENT_HEADS must be empty, 0 or 1."
[[ "$INDEPENDENT_HEADS" != 1 || "$INDEPENDENT_DECODERS" == 1 ]] ||
    fail "INDEPENDENT_HEADS=1 requires INDEPENDENT_DECODERS=1."
[[ "$JOINT_EPOCHS" =~ ^(0|[1-9][0-9]*)$ ]] || fail "JOINT_EPOCHS must be a nonnegative integer."
[[ "$JOINT_EPOCHS" == 0 || "$INDEPENDENT_DECODERS" == 1 ]] ||
    fail "JOINT_EPOCHS requires independent decoders."
[[ "$TTT_EPOCHS" =~ ^[1-9][0-9]*(,[1-9][0-9]*){0,6}$ ]] || fail "Invalid TTT_EPOCHS."
IFS=, read -r -a counts <<< "$TTT_EPOCHS"
(( ${#counts[@]} == 1 || ${#counts[@]} == 7 )) || fail "TTT_EPOCHS needs one or seven positive integers."

# A graceful interruption can return exit code 0. Use the trainer's committed
# checkpoint selector and wait for validation to finalize the last epoch.
stage_status() {
    "$PYTHON" - "$stage/checkpoints" "$ttt" "$epochs" "$previous" \
        "$INDEPENDENT_DECODERS" "$INDEPENDENT_FUSION" "$INDEPENDENT_HEADS" "$joint" <<'PY'
import json
import sys
from pathlib import Path

from speculators.train.checkpointer import SingleGPUCheckpointer
from speculators.train.config import TrainConfig

directory, steps, epochs, source, independent, fusion, heads, joint = sys.argv[1:]
path = Path(directory)
cfg = TrainConfig.resolve(["--config", str(path / "run.yaml")])
if cfg.draft.independent_decoders != (independent == "1"):
    sys.exit(f"INDEPENDENT_DECODERS conflicts with {path / 'run.yaml'}.")
if cfg.draft.independent_fusion != (fusion == "1"):
    sys.exit(f"INDEPENDENT_FUSION conflicts with {path / 'run.yaml'}.")
if heads and cfg.draft.independent_heads != (heads == "1"):
    sys.exit(f"INDEPENDENT_HEADS conflicts with {path / 'run.yaml'}.")
if cfg.draft.leagle_joint_training != (joint == "1"):
    sys.exit(f"LEAGLE_JOINT_TRAINING conflicts with {path / 'run.yaml'}.")
if (cfg.speculator_type != "leagle" or cfg.loss.ttt_steps != int(steps)
        or cfg.trainer.epochs != int(epochs) or cfg.draft.leagle_block_size != 1
        or Path(cfg.draft.from_pretrained or "").resolve() != Path(source).resolve()):
    sys.exit(f"Stage settings differ from {path / 'run.yaml'}. Check OUTPUT_DIR, TTT_EPOCHS and JOINT_EPOCHS.")
saved = SingleGPUCheckpointer(path)
latest = saved.prev_path
if latest is None or not (latest / saved.COMMIT_FILENAME).is_file():
    sys.exit(f"No complete checkpoint in {path}. Check the stage log before restarting.")
model = json.loads((latest / "config.json").read_text(encoding="utf-8"))
expected = int(steps) if cfg.draft.independent_decoders else 1
if (model.get("independent_decoders", False) != cfg.draft.independent_decoders
        or model.get("independent_fusion", False) != cfg.draft.independent_fusion
        or model.get("independent_heads", False) != cfg.draft.independent_heads
        or model.get("num_step_decoders", 1) != expected):
    sys.exit(f"Decoder layout in {latest} does not match the TTT schedule.")
state = json.loads((latest / "training_state.json").read_text(encoding="utf-8"))
if state.get("leagle_joint_training", False) is not cfg.draft.leagle_joint_training:
    sys.exit(f"LEAGLE_JOINT_TRAINING conflicts with the training state in {latest}.")
done = state["epoch"] == int(epochs) - 1 and state["epoch_complete"] and state.get("epoch_finalized")
print(int(cfg.draft.independent_heads), cfg.optimizer.lr, latest.as_posix() if done else "")
PY
}

run_stage() {
    local ttt="$1" epochs="$2" joint="${3:-0}" name="ttt_$1"
    local stage_lr="$LR" resume_stage=0 status completed pid
    if [[ "$joint" == 1 ]]; then
        name+="_joint"
        # When appending to a completed run, reuse its base LR even if LR is unset.
        stage_lr="$previous_lr"
    fi
    local stage="${OUTPUT_DIR%/}/$name"
    if [[ -e "$stage/checkpoints" ]]; then
        [[ "$RESUME" == 1 ]] || fail "Existing stage $stage. Use RESUME=1 or change OUTPUT_DIR."
        status="$(stage_status)"
        read -r INDEPENDENT_HEADS stage_lr completed <<< "$status"
        if [[ -n "$completed" ]]; then
            previous_lr="$stage_lr"
            previous="$completed"
            echo "Skipping completed $name ($previous)" >&2
            return
        fi
        resume_stage=1
    fi

    echo "TTT=$ttt/7, joint=$joint, epochs=$epochs, resume=$resume_stage, output=$stage" >&2
    TTT_STEPS="$ttt" EPOCHS="$epochs" DRAFT_MODEL="$previous" RESUME="$resume_stage" DRY_RUN="$DRY_RUN" \
        OUTPUT_DIR="$stage" RUN_NAME="${RUN_NAME}_$name" LEAGLE_FOREGROUND=1 \
        LEAGLE_JOINT_TRAINING="$joint" LR="$stage_lr" \
        launch_stage &
    pid=$!
    trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true; exit 130' INT TERM
    wait "$pid" || fail "$name failed. Check $stage/logs before continuing."
    trap - INT TERM

    if [[ "$DRY_RUN" == 1 ]]; then
        previous_lr="$stage_lr"
        previous="$stage/checkpoints/$((epochs-1))"
    else
        status="$(stage_status)"
        read -r INDEPENDENT_HEADS previous_lr previous <<< "$status"
        [[ -n "$previous" ]] || fail "$name interrupted. Rerun with RESUME=1."
    fi
}

previous="$DRAFT_MODEL"
for ttt in {1..7}; do
    run_stage "$ttt" "${counts[ttt-1]:-${counts[0]}}"
done
if [[ "$JOINT_EPOCHS" != 0 ]]; then run_stage 7 "$JOINT_EPOCHS" 1; fi
echo "TTT=7 final checkpoint: $previous" >&2
