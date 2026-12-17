#!/usr/bin/env bash
# Shared launcher sourced only by the two Qwen3-4B offline recipes.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "$REPO_ROOT/examples/train/common/ascend_training_env.sh"
DATA_PATH="${DATA_PATH:-../../datasets/open_perfectblend_qwen3_4b_700k}"
# LEAGLE expands its token frequency path before calling launch_offline.
if [[ -n "${RESAMPLED_DIR:-}" ]]; then DATA_PATH="${RESAMPLED_DIR%/}/data"; fi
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
    "$PYTHON" - "$DRY_RUN" "$@" <<'PY'
import json
import os
import sys
from pathlib import Path

def read_ready(root):
    path = root / "ready.json"
    if not path.is_file():
        sys.exit("Resampling is incomplete. Finish generation before offline training.")
    return json.loads(path.read_text(encoding="utf-8"))

preview, algorithm, *args = sys.argv[1:]
bundle = os.environ.get("RESAMPLED_DIR")
if preview == "1":
    print(read_ready(Path(bundle))["max_seq_len"])
    sys.exit()

from datasets import load_from_disk
from hs_connectors.cache_io import cache_indices
from speculators.train.config import TrainConfig

cfg = TrainConfig.resolve(args).flatten()
if cfg["speculator_type"] != algorithm:
    sys.exit(f"Expected a {algorithm} checkpoint. Check OUTPUT_DIR.")
backend = cfg["hidden_states_backend"]
if cfg["legacy_data"] or not cfg.get("hidden_states_path") or backend not in ("file", "speczip"):
    sys.exit("Expected an Arrow dataset and a local HS cache.")
cache = Path(cfg["hidden_states_path"]).resolve()
if os.environ.get("SPECZIP_CACHE") and Path(os.environ["SPECZIP_CACHE"]).resolve() != cache:
    sys.exit("SPECZIP_CACHE conflicts with the saved run.")
if os.environ.get("MAX_SAMPLES") and int(os.environ["MAX_SAMPLES"]) != cfg["max_samples"]:
    sys.exit("MAX_SAMPLES conflicts with the saved train/validation split.")
data = Path(cfg["data_path"]).resolve()
model = Path(cfg["verifier_name_or_path"]).resolve()
if backend == "speczip" and not (cache / "speczip.safetensors").is_file():
    sys.exit(f"Missing SpecZip codebook in {cache}. Check SPECZIP_CACHE.")
if not data.is_dir() or not model.is_dir():
    sys.exit("Check MODEL and DATA_PATH. Run from the repository root.")
if algorithm == "leagle" and not (data / "token_freq.pt").is_file():
    if not all((data / f"{name}-151936.npy").is_file() for name in ("d2t", "t2d")):
        sys.exit(f"Missing token_freq.pt or paired full vocabulary mappings in {data}.")
rows = len(load_from_disk(str(data)))
root = cache.parent
longest = 0
if bundle and Path(bundle).resolve() != root:
    sys.exit("RESAMPLED_DIR conflicts with the saved run.")
if backend == "file" or bundle or (root / "identity.json").exists():
    ready = read_ready(root)
    if (cache != root / "hidden_states" or data != root / "data"
            or ready["backend"] != backend or ready["rows"] != rows):
        sys.exit("Resampled data, backend and cache must match the same completed run.")
    identity = json.loads((root / "identity.json").read_text(encoding="utf-8"))["identity"]
    if identity["target_layer_ids"] != list(cfg["target_layer_ids"]) or identity["model"] != str(model):
        sys.exit("Model or target layers differ from the resampling run.")
    longest = ready["max_seq_len"]
    if ("--config" in args or "--total-seq-len" in args) and cfg["total_seq_len"] < longest:
        print(f"Warning: SEQ_LENGTH={cfg['total_seq_len']} truncates long rows. "
              f"Full dataset maximum is {longest} tokens.", file=sys.stderr)
count = min(rows, cfg["max_samples"] or rows)
split = int(count * cfg["train_data_ratio"])
if not 0 < split < count:
    sys.exit("Need non-empty train and validation splits. Check MAX_SAMPLES and TRAIN_DATA_RATIO.")
existing = cache_indices(cache)
gap = next((i for i in range(count) if i not in existing), None)
if gap is not None:
    sys.exit(f"Missing {cache / f'hs_{gap}.safetensors'} among the first {count} rows. "
             "Finish generation or set MAX_SAMPLES to the generated prefix for a new run.")
print(longest, f"{backend} cache {cache} covers {count} rows ({split} train, {count - split} validation).")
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
            cache="${RESAMPLED_DIR%/}/hidden_states"
            [[ -f "$cache/speczip.safetensors" ]] || backend=file
        fi
        args=(
            --speculator-type "$method" --no-resume-from-checkpoint
            --verifier-name-or-path "${MODEL:-../../Qwen3-4B}" --data-path "$DATA_PATH"
            --hidden-states-backend "$backend" --hidden-states-path "$cache"
            --target-layer-ids 1 9 17 25 33 --draft-attn-impl sdpa
            --epochs "${EPOCHS:-$epochs}" --seed "${SEED:-42}" --run-name "$run" --logger tensorboard
            --train-data-ratio "${TRAIN_DATA_RATIO:-0.9}"
            --num-workers "${NUM_WORKERS:-4}" --prefetch-factor "${PREFETCH_FACTOR:-2}"
            --hidden-states-dtype bfloat16 --noise-std "${NOISE_STD:-0.05}" --max-anchors "${MAX_ANCHORS:-512}"
            --loss-implementation legacy --loss-fn '{"ce": 0.1, "tv": 0.9}'
            --optimizer adamw --lr "${LR:-6e-4}" --weight-decay 0.0
            --scheduler-type cosine --scheduler-warmup-ratio 0.04
            "$@"
        )
        if [[ -n "${MAX_SAMPLES:-}" ]]; then args+=(--max-samples "$MAX_SAMPLES"); fi
        if [[ -n "${SEQ_LENGTH:-}" ]]; then args+=(--total-seq-len "$SEQ_LENGTH"); fi
    fi
    args+=(--on-missing raise
           --save-path "$checkpoints" --log-dir "$out/tensorboard")

    configure_ascend_training_env
    export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
    export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/hs_connectors/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
    local pid_file="$logs/train.pid" previous_pid
    if [[ "$DRY_RUN" == 0 ]]; then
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
    fi
    # One preflight returns the maximum and a summary. Preview needs only metadata.
    local result longest=0 summary
    if [[ "$DRY_RUN" == 0 || ( "$RESUME" == 0 && -n "${RESAMPLED_DIR:-}" &&
            -z "${SEQ_LENGTH:-}" && -f "$RESAMPLED_DIR/ready.json" ) ]]; then
        result="$(check_offline_data "$method" "${args[@]}")"
        read -r longest summary <<< "${result##*$'\n'}"
        [[ "$longest" =~ ^[0-9]+$ ]] || fail "Invalid maximum sequence length."
        [[ -z "$summary" ]] || echo "$summary"
    fi
    if [[ "$RESUME" == 0 && -z "${SEQ_LENGTH:-}" ]]; then
        args+=(--total-seq-len "$((longest > 3072 ? (longest + 127) / 128 * 128 : 3072))")
    fi
    cmd=(env ASCEND_RT_VISIBLE_DEVICES="$TRAIN_NPUS" "$PYTHON" -m torch.distributed.run
        --standalone --nproc_per_node "${#devices[@]}" -m speculators.train "${args[@]}")
    if [[ "$DRY_RUN" == 1 ]]; then
        printf '%q ' "${cmd[@]}"
        printf '\n'
        return
    fi
    mkdir -p "$logs"
    local log_file="$logs/train_$(date +%Y%m%d_%H%M%S)_$$.log"
    nohup "${cmd[@]}" > "$log_file" 2>&1 &
    local pid=$!
    echo "$pid" > "$pid_file"
    echo "Started offline $method, PID $pid, NPUs $TRAIN_NPUS"
    echo "Log: $log_file"
    echo "Checkpoints: $checkpoints"
}
