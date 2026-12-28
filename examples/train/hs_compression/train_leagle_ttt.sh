#!/usr/bin/env bash
# Train DAL (independent decoders) or LEAGLE (shared decoder) with width 1.
set -euo pipefail

# Edit these values directly. Environment variables take precedence.
settings=(
    TTT_EPOCHS=1       # One count or seven, e.g. 1,1,1,1,1,1,3
    COPY_PREVIOUS_DECODER=1  # DAL growth: 1 copies the last position, 0 initializes fresh weights
    JOINT_ON_GROWTH=1  # DAL TTT=2..7: 1 trains all positions, 0 only the new one
    JOINT_EPOCHS=0     # Extra joint epochs after TTT=7
    RUN_NAME=qwen3_4b_700k_leagle_ttt1_7
    OUTPUT_DIR=""      # Empty uses ./output/<RUN_NAME>
    RESUME=0
    DRY_RUN=0
    PYTHON=python

    # Model, dataset and offline hidden states
    MODEL=../../Qwen3-4B
    DRAFT_MODEL=""     # Optional initializer for TTT=1
    DATA_PATH=../../datasets/open_perfectblend_qwen3_4b_700k
    SPECZIP_CACHE=""   # Empty uses ./zipped_hs/qwen3_4b_700k
    RESAMPLED_DIR=""   # Alternative to SPECZIP_CACHE
    MAX_SAMPLES=""     # Empty selects all rows
    SEQ_LENGTH=auto    # 3072, extended for long resampled rows
    TRAIN_DATA_RATIO=0.9

    # Per-position layers. Use 1,1,1 for all independent, 1,0,0 for decoder only,
    # or 0,0,0 for all shared. Existing weights supply their own head layout.
    INDEPENDENT_DECODERS=1  # 1 = DAL, 0 = LEAGLE
    INDEPENDENT_FUSION=1
    INDEPENDENT_HEADS=1

    # Devices, CPU decompression and logging
    TRAIN_NPUS=0,1,2,3,4,5,6,7
    NUM_WORKERS=16
    PREFETCH_FACTOR=4
    LOG_FREQ=10
    PROFILE_FREQ=""
    LEAGLE_ASCEND_VECTOR_LOSS=0

    # Training
    LR=6e-4
    SEED=42
    MAX_ANCHORS=3072
    NOISE_STD=0.05
    NUM_LAYERS=1
    NUM_LOOPS=1
    LOOP_MODE=full
    LEAGLE_LOOP_HS_LOSS=0
    LEAGLE_LOOP_HS_LOSS_WEIGHT=0.1
    FSDP_SHARD=0
    ACTIVATION_CHECKPOINTING=0
)

# Only used when creating a new head at TTT=1.
head_settings=(
    CANDIDATE_HEAD=1
    CANDIDATE_RERANK=0
    CANDIDATE_HEAD_RANK=""  # SlimSpec uses hidden_size // 8 (320 for Qwen3-4B)
    CANDIDATE_TOP_K=128
    CANDIDATE_HEAD_LOSS_WEIGHT=1.0
    CANDIDATE_HEAD_CHUNK_SIZE=32
)

# New stages only. A resumed stage uses its saved settings.
stage_settings=(
    LEAGLE_SAFE_OPTIMIZATIONS=1
    LEAGLE_NUMERICAL_OPTIMIZATIONS=1
    LEAGLE_ATTN_CHUNK_SIZE=4096
    LEAGLE_LOSS_CHUNK_SIZE=4096
    LEAGLE_ATTENTION_MASK_CACHE_MB=4096
    LEAGLE_TEACHER_CACHE_MB=4096
    LEAGLE_CHECKPOINT_ATTN_CHUNKS=""
    LEAGLE_CHECKPOINT_LOSS_CHUNKS=""
    LEAGLE_DDP_BUCKET_CAP_MB=""
)

# Apply only missing settings. An explicitly empty optimization group enables manual flags.
new_head_keys=()
apply_settings() {
    local entry key
    for entry in "$@"; do
        key=${entry%%=*}
        if [[ -n "${!key:-}" || ( "$key" == LEAGLE_*_OPTIMIZATIONS && -v "$key" ) ]]; then
            continue
        fi
        export "$entry"
        if [[ "$key" == CANDIDATE_* ]]; then new_head_keys+=("$key"); fi
    done
}

# Keep the original command-line shortcuts for existing launch commands.
if [[ -z "${TTT_EPOCHS:-}" && -n "${EPOCHS:-}" ]]; then TTT_EPOCHS="$EPOCHS"; fi
if [[ -n "${INDEPENDENT_DECODERS:-}" && -z "${INDEPENDENT_FUSION:-}" ]]; then
    export INDEPENDENT_FUSION=0
elif [[ "${INDEPENDENT_FUSION:-}" == 0 && -z "${INDEPENDENT_DECODERS:-}" ]]; then
    export INDEPENDENT_DECODERS=0
fi
explicit_heads=false
if [[ -n "${INDEPENDENT_HEADS:-}" ]]; then explicit_heads=true; fi
apply_settings "${settings[@]}"
if [[ -z "$OUTPUT_DIR" ]]; then OUTPUT_DIR="./output/$RUN_NAME"; fi

# Existing weights supply the head layout unless overridden explicitly.
if [[ -n "$DRAFT_MODEL" || -e "$OUTPUT_DIR/ttt_1/checkpoints" ]]; then
    if [[ "$explicit_heads" == false ]]; then INDEPENDENT_HEADS=""; fi
else
    apply_settings "${head_settings[@]}"
    if [[ "$explicit_heads" == false && ( "$INDEPENDENT_FUSION" == 0 || "$CANDIDATE_HEAD" == 0 || "$CANDIDATE_RERANK" == 1 ) ]]; then
        INDEPENDENT_HEADS=0
    fi
fi

launch_stage() {
    if [[ "$RESUME" == 0 ]]; then
        apply_settings "${stage_settings[@]}"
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
[[ "$COPY_PREVIOUS_DECODER" =~ ^[01]$ ]] || fail "COPY_PREVIOUS_DECODER must be 0 or 1."
[[ "$JOINT_ON_GROWTH" =~ ^[01]$ ]] || fail "JOINT_ON_GROWTH must be 0 or 1."
[[ "$JOINT_EPOCHS" =~ ^(0|[1-9][0-9]*)$ ]] || fail "JOINT_EPOCHS must be a nonnegative integer."
[[ "$JOINT_EPOCHS" == 0 || "$INDEPENDENT_DECODERS" == 1 ]] ||
    fail "JOINT_EPOCHS requires independent decoders."
[[ "$TTT_EPOCHS" =~ ^[1-9][0-9]*(,[1-9][0-9]*){0,6}$ ]] || fail "Invalid TTT_EPOCHS."
IFS=, read -r -a counts <<< "$TTT_EPOCHS"
(( ${#counts[@]} == 1 || ${#counts[@]} == 7 )) || fail "TTT_EPOCHS needs one or seven positive integers."
if [[ "$INDEPENDENT_DECODERS" == 1 ]]; then variant=DAL; else variant=LEAGLE; fi

# A graceful interruption can return exit code 0. Use the trainer's committed
# checkpoint selector and wait for validation to finalize the last epoch.
stage_status() {
    "$PYTHON" - "$stage/checkpoints" "$ttt" "$epochs" "$previous" \
        "$INDEPENDENT_DECODERS" "$INDEPENDENT_FUSION" "$INDEPENDENT_HEADS" "$joint" "$1" <<'PY'
import json
import sys
from pathlib import Path

from speculators.train.checkpointer import SingleGPUCheckpointer
from speculators.train.config import TrainConfig

directory, steps, epochs, source, independent, fusion, heads, joint, phase = sys.argv[1:]
path = Path(directory)
cfg = TrainConfig.resolve(["--config", str(path / "run.yaml")])
if cfg.draft.independent_decoders != (independent == "1"):
    sys.exit(f"INDEPENDENT_DECODERS conflicts with {path / 'run.yaml'}.")
if cfg.draft.independent_fusion != (fusion == "1"):
    sys.exit(f"INDEPENDENT_FUSION conflicts with {path / 'run.yaml'}.")
if heads and cfg.draft.independent_heads != (heads == "1"):
    sys.exit(f"INDEPENDENT_HEADS conflicts with {path / 'run.yaml'}.")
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
# Completed growth stages only supply weights. An interrupted stage also
# restores the optimizer and must keep the same set of trainable parameters.
if cfg.draft.leagle_joint_training != (joint == "1"):
    if independent != "1" or steps == "1" or path.parent.name != f"ttt_{steps}" or phase != "resume":
        sys.exit(f"LEAGLE_JOINT_TRAINING conflicts with {path / 'run.yaml'}.")
    if not done:
        sys.exit(f"Unfinished stage {path.parent} requires JOINT_ON_GROWTH="
                 f"{int(cfg.draft.leagle_joint_training)} to restore its optimizer.")
print(int(cfg.draft.independent_heads), cfg.optimizer.lr, latest.as_posix() if done else "")
PY
}

run_stage() {
    local ttt="$1" epochs="$2" joint="${3:-0}" name="ttt_$1"
    local stage_lr="$LR" resume_stage=0 status completed pid
    if [[ "$joint" == 1 ]]; then
        name+="_joint"
        local COPY_PREVIOUS_DECODER=1  # The extra joint stage adds no decoder.
        # When appending to a completed run, reuse its base LR even if LR is unset.
        stage_lr="$previous_lr"
    elif [[ "$INDEPENDENT_DECODERS" == 1 && "$ttt" != 1 ]]; then
        joint="$JOINT_ON_GROWTH"
    fi
    local stage="${OUTPUT_DIR%/}/$name"
    if [[ -e "$stage/checkpoints" ]]; then
        [[ "$RESUME" == 1 ]] || fail "Existing stage $stage. Use RESUME=1 or change OUTPUT_DIR."
        status="$(stage_status resume)"
        read -r INDEPENDENT_HEADS stage_lr completed <<< "$status"
        if [[ -n "$completed" ]]; then
            previous_lr="$stage_lr"
            previous="$completed"
            echo "[$variant] Skipping completed $name ($previous)" >&2
            return
        fi
        resume_stage=1
    fi

    echo "[$variant] TTT=$ttt/7, joint=$joint, epochs=$epochs, resume=$resume_stage, output=$stage" >&2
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
        status="$(stage_status verify)"
        read -r INDEPENDENT_HEADS previous_lr previous <<< "$status"
        [[ -n "$previous" ]] || fail "$name interrupted. Rerun with RESUME=1."
    fi
}

previous="$DRAFT_MODEL"
for ttt in {1..7}; do
    if (( ${#counts[@]} == 1 )); then
        run_stage "$ttt" "$TTT_EPOCHS"
    else
        run_stage "$ttt" "${counts[ttt-1]}"
    fi
    # Later stages inherit the trained head. Keep explicit command-line overrides.
    if (( ttt == 1 )); then unset "${new_head_keys[@]}"; fi
done
if [[ "$JOINT_EPOCHS" != 0 ]]; then run_stage 7 "$JOINT_EPOCHS" 1; fi
echo "[$variant] TTT=7 final checkpoint: $previous" >&2
