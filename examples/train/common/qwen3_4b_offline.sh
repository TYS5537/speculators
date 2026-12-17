#!/usr/bin/env bash
# Shared launcher sourced only by the two Qwen3-4B offline recipes.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "$REPO_ROOT/examples/train/common/ascend_training_env.sh"
DATA_PATH="${DATA_PATH:-../../datasets/open_perfectblend_qwen3_4b_700k}"
TRAIN_NPUS="${TRAIN_NPUS:-0,1,2,3,4,5,6,7}"
PYTHON="${PYTHON:-python}"
RESUME="${RESUME:-0}"
DRY_RUN="${DRY_RUN:-0}"

fail() { echo "$*" >&2; exit 2; }
(( $# == 0 )) || fail "Use environment variables, e.g. MAX_SAMPLES=100000 bash $0"
[[ "$TRAIN_NPUS" =~ ^[0-9]+(,[0-9]+)*$ ]] || fail "TRAIN_NPUS must list device IDs."
[[ "$RESUME" =~ ^[01]$ && "$DRY_RUN" =~ ^[01]$ ]] || fail "RESUME and DRY_RUN must be 0 or 1."
if [[ -n "${MAX_SAMPLES:-}" && ! "$MAX_SAMPLES" =~ ^([2-9]|[1-9][0-9]+)$ ]]; then
    fail "MAX_SAMPLES must be an integer >= 2 for a train/validation split."
fi

# Check the prefix once, before allocating any NPUs. Never derive a split
# from the number of files: a gap must not silently change the validation set.
check_offline_data() {
    "$PYTHON" - "$@" <<'PY'
import json
import os
import sys
from pathlib import Path

from datasets import load_from_disk
from hs_connectors.cache_io import cache_indices
from speculators.train.config import TrainConfig

algorithm, *args = sys.argv[1:]
cfg = TrainConfig.resolve(args).flatten()
if cfg["speculator_type"] != algorithm:
    sys.exit(f"Expected a {algorithm} checkpoint. Check OUTPUT_DIR.")
backend = cfg["hidden_states_backend"]
if cfg["legacy_data"] or not cfg.get("hidden_states_path") or backend not in ("file", "speczip"):
    sys.exit("Expected an Arrow dataset and a local HS cache.")
cache = Path(cfg["hidden_states_path"])
if os.environ.get("SPECZIP_CACHE") and Path(os.environ["SPECZIP_CACHE"]).resolve() != cache.resolve():
    sys.exit("SPECZIP_CACHE conflicts with the saved run.")
if os.environ.get("MAX_SAMPLES") and int(os.environ["MAX_SAMPLES"]) != cfg["max_samples"]:
    sys.exit("MAX_SAMPLES conflicts with the saved train/validation split.")
data = Path(cfg["data_path"])
if backend == "speczip" and not (cache / "speczip.safetensors").is_file():
    sys.exit(f"Missing SpecZip codebook in {cache}. Check SPECZIP_CACHE.")
if not data.is_dir() or not Path(cfg["verifier_name_or_path"]).is_dir():
    sys.exit("Check MODEL and DATA_PATH. Run from the repository root.")
if algorithm == "leagle" and not (data / "token_freq.pt").is_file():
    if not all((data / f"{name}-151936.npy").is_file() for name in ("d2t", "t2d")):
        sys.exit(f"Missing token_freq.pt or paired full vocabulary mappings in {data}.")
rows = len(load_from_disk(str(data)))
root = cache.resolve().parent
if os.environ.get("RESAMPLED_DIR") and Path(os.environ["RESAMPLED_DIR"]).resolve() != root:
    sys.exit("RESAMPLED_DIR conflicts with the saved run.")
if backend == "file" or os.environ.get("RESAMPLED_DIR") or (root / "identity.json").exists():
    if not (root / "ready.json").is_file():
        sys.exit("Resampling is incomplete. Finish generation before offline training.")
    ready = json.loads((root / "ready.json").read_text(encoding="utf-8"))
    if cfg["total_seq_len"] < ready["max_seq_len"]:
        print(f"Warning: SEQ_LENGTH={cfg['total_seq_len']} truncates long rows. "
              f"Full dataset maximum is {ready['max_seq_len']} tokens.", file=sys.stderr)
    if (cache.resolve() != root / "hidden_states" or data.resolve() != root / "data"
            or ready["backend"] != backend or ready["rows"] != rows):
        sys.exit("Resampled data, backend and cache must match the same completed run.")
    identity = json.loads((root / "identity.json").read_text(encoding="utf-8"))["identity"]
    if (identity["target_layer_ids"] != list(cfg["target_layer_ids"])
            or identity["model"] != str(Path(cfg["verifier_name_or_path"]).resolve())):
        sys.exit("Model or target layers differ from the resampling run.")
count = min(rows, cfg["max_samples"] or rows)
split = int(count * cfg["train_data_ratio"])
if not 0 < split < count:
    sys.exit("Need non-empty train and validation splits. Check MAX_SAMPLES and TRAIN_DATA_RATIO.")
existing = cache_indices(cache)
gap = next((i for i in range(count) if i not in existing), None)
if gap is not None:
    sys.exit(f"Missing {cache / f'hs_{gap}.safetensors'} among the first {count} rows. "
             "Finish generation or set MAX_SAMPLES to the generated prefix for a new run.")
print(f"{backend} cache {cache} covers {count} rows ({split} train, {count - split} validation).")
PY
}

launch_offline() {
    local method="$1" epochs="$2"
    shift 2
    local run="${RUN_NAME:-qwen3_4b_700k_${method}_offline}"
    local out="${OUTPUT_DIR:-./output/$run}"
    local checkpoints="$out/checkpoints" logs="$out/logs"
    local -a args devices cmd
    IFS=',' read -r -a devices <<< "$TRAIN_NPUS"
    local device
    local -A seen=()
    for device in "${devices[@]}"; do
        [[ -z "${seen[$device]:-}" ]] || fail "Duplicate device $device in TRAIN_NPUS."
        seen[$device]=1
    done
    if [[ "$RESUME" == 1 ]]; then
        # Inherit the original cache, data prefix, and model hyperparameters.
        args=(--config "$checkpoints/run.yaml" --resume-from-checkpoint)
    else
        local backend=speczip cache="${SPECZIP_CACHE:-./zipped_hs/qwen3_4b_700k}"
        if [[ -n "${RESAMPLED_DIR:-}" ]]; then
            [[ -z "${SPECZIP_CACHE:-}" ]] || fail "Set only one of RESAMPLED_DIR and SPECZIP_CACHE."
            DATA_PATH="${RESAMPLED_DIR%/}/data"
            cache="${RESAMPLED_DIR%/}/hidden_states"
            [[ -f "$cache/speczip.safetensors" ]] || backend=file
            # Keep final-token supervision when a regenerated chat exceeds 3072 tokens.
            if [[ -z "${SEQ_LENGTH:-}" && -f "$RESAMPLED_DIR/ready.json" ]]; then
                SEQ_LENGTH="$("$PYTHON" - "$RESAMPLED_DIR/ready.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as source:
    longest = json.load(source)["max_seq_len"]
print(max(3072, ((longest + 127) // 128) * 128))
PY
)"
            fi
        fi
        args=(
            --speculator-type "$method" --no-resume-from-checkpoint
            --verifier-name-or-path "${MODEL:-../../Qwen3-4B}" --data-path "$DATA_PATH"
            --hidden-states-backend "$backend" --hidden-states-path "$cache"
            --target-layer-ids 1 9 17 25 33 --draft-attn-impl sdpa
            --epochs "${EPOCHS:-$epochs}" --seed "${SEED:-42}" --run-name "$run" --logger tensorboard
            --total-seq-len "${SEQ_LENGTH:-3072}" --train-data-ratio "${TRAIN_DATA_RATIO:-0.9}"
            --num-workers "${NUM_WORKERS:-4}" --prefetch-factor "${PREFETCH_FACTOR:-2}"
            --hidden-states-dtype bfloat16 --noise-std "${NOISE_STD:-0.05}" --max-anchors "${MAX_ANCHORS:-512}"
            --loss-implementation legacy --loss-fn '{"ce": 0.1, "tv": 0.9}'
            --optimizer adamw --lr "${LR:-6e-4}" --weight-decay 0.0
            --scheduler-type cosine --scheduler-warmup-ratio 0.04
            "$@"
        )
        if [[ -n "${MAX_SAMPLES:-}" ]]; then args+=(--max-samples "$MAX_SAMPLES"); fi
    fi
    args+=(--on-missing raise
           --save-path "$checkpoints" --log-dir "$out/tensorboard")

    configure_ascend_training_env
    export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
    export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/hs_connectors/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
    cmd=(env ASCEND_RT_VISIBLE_DEVICES="$TRAIN_NPUS" "$PYTHON" -m torch.distributed.run
        --standalone --nproc_per_node "${#devices[@]}" -m speculators.train "${args[@]}")
    if [[ "$DRY_RUN" == 1 ]]; then
        printf '%q ' "${cmd[@]}"
        printf '\n'
        return
    fi

    local pid_file="$logs/train.pid" previous_pid
    if [[ -f "$pid_file" ]]; then
        read -r previous_pid < "$pid_file" || true
        if [[ "$previous_pid" =~ ^[0-9]+$ ]] && kill -0 "$previous_pid" 2>/dev/null; then
            fail "Trainer $previous_pid is still running in $out."
        fi
    fi
    if [[ "$RESUME" == 1 ]]; then
        [[ -f "$checkpoints/run.yaml" ]] || fail "Missing $checkpoints/run.yaml for RESUME=1."
        if ! compgen -G "$checkpoints/*/training_state.json" >/dev/null &&
           ! compgen -G "$checkpoints/.previous-*/training_state.json" >/dev/null; then
            fail "No saved training progress in $checkpoints."
        fi
    elif [[ -e "$checkpoints" || -e "$pid_file" ]]; then
        fail "Run directory already used: $out. Set RESUME=1 or choose a new OUTPUT_DIR."
    fi
    check_offline_data "$method" "${args[@]}"
    mkdir -p "$logs"
    local log_file="$logs/train_$(date +%Y%m%d_%H%M%S)_$$.log"
    nohup "${cmd[@]}" > "$log_file" 2>&1 &
    local pid=$!
    echo "$pid" > "$pid_file"
    echo "Started offline $method, PID $pid, NPUs $TRAIN_NPUS"
    echo "Log: $log_file"
    echo "Checkpoints: $checkpoints"
}
