"""Offline launchers use the original training recipes and only local rows."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from datasets import Dataset

from speculators.train.config import TrainConfig
from speculators.train.leagle_optimizations import NUMERICAL_OPTIONS, SAFE_OPTIONS
from tests.standalone.test_qwen4b_bestarch_scripts import BASH, training_arguments
from tests.unit.train.config.test_eagle_train_scripts import launch_args

ROOT = Path(__file__).resolve().parents[4]
RECIPES = ROOT / "examples/train/hs_compression"
pytestmark = pytest.mark.skipif(not BASH, reason="Bash required for the launchers")


def _script(method, *, preview=True, cwd=ROOT, recipes=RECIPES, **env):
    # Source the actual recipe with inert process launch and networking.
    shell = """
    nohup() { printf '%q ' "$@"; }
    curl() { echo 'unexpected network probe' >&2; exit 99; }
    source "$0"
    wait
    """
    return subprocess.run(  # noqa: S603 -- Fixed recipes, no distributed jobs.
        [BASH, "-c", shell, str(recipes / f"train_{method}.sh")],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        env={
            **os.environ,
            "PYTHON": Path(sys.executable).as_posix(),
            "DRY_RUN": str(int(preview)),
            "RESUME": "0",
            "TRAIN_NPUS": "",
            "SPECZIP_CACHE": "",
            "RESAMPLED_DIR": "",
            "SEQ_LENGTH": "",
            "MAX_SAMPLES": "",
            "OUTPUT_DIR": "",
            **env,
        },
    )


def _preview(method, **env):
    result = _script(method, **env)
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    args = command[command.index("speculators.train") + 1 :]
    assert "--vllm-endpoint" not in args
    assert "--on-generate" not in args
    return command, TrainConfig.resolve(args)


@pytest.mark.parametrize("method", ["leagle", "dspark"])
def test_offline_defaults_match_training_recipe(method):
    command, config = _preview(method)
    assert "ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7" in command
    assert command[command.index("--nproc_per_node") + 1] == "8"
    flat = config.flatten()
    assert flat["hidden_states_backend"] == "speczip"
    assert flat["hidden_states_path"] == "./zipped_hs/qwen3_4b_700k"
    assert flat["on_missing"] == "raise"
    assert flat["total_seq_len"] == 3072
    assert flat["max_samples"] is None
    assert flat["save_path"] == f"./output/qwen3_4b_700k_{method}_offline/checkpoints"
    original = TrainConfig.resolve(
        launch_args("leagle")
        if method == "leagle"
        else training_arguments("train_dspark.sh")
    ).flatten()
    changed = {key for key, value in original.items() if flat.get(key) != value}
    assert changed <= {
        "hidden_states_path",
        "hidden_states_backend",
        "on_missing",
        "vllm_endpoint",
        "run_name",
        "save_path",
        "log_dir",
        "num_workers",
        "prefetch_factor",
    }


@pytest.mark.parametrize("method", ["leagle", "dspark"])
def test_recipe_runs_alone_with_editable_sequence_length(method, tmp_path):
    # Only copy this recipe. No sibling script or shared shell preset is present.
    name = f"train_{method}.sh"
    source = (RECIPES / name).read_text(encoding="utf-8")
    edited = source.replace("${SEQ_LENGTH:-auto}", "${SEQ_LENGTH:-8192}", 1)
    (tmp_path / name).write_text(edited, encoding="utf-8", newline="\n")
    for override, expected in [("", 8192), ("4096", 4096)]:
        command, config = _preview(
            method, recipes=tmp_path, cwd=tmp_path, SEQ_LENGTH=override
        )
        assert command.count("--total-seq-len") == 1
        assert config.speculator_type == method
        assert config.flatten()["total_seq_len"] == expected


def test_leagle_offline_ascend_and_memory_options(monkeypatch):
    monkeypatch.delenv("LEAGLE_ASCEND_VECTOR_LOSS", raising=False)
    command, config = _preview(
        "leagle",
        FSDP_SHARD="1",
        ACTIVATION_CHECKPOINTING="1",
        LEAGLE_CHECKPOINT_ATTN_CHUNKS="0",
        LEAGLE_CHECKPOINT_LOSS_CHUNKS="1",
        PROFILE_FREQ="20",
    )
    assert (
        "LEAGLE_ASCEND_VECTOR_LOSS=1" in command[: command.index("speculators.train")]
    )
    trainer = config.trainer
    assert trainer.fsdp_shard
    assert trainer.activation_checkpointing
    assert trainer.leagle_fsdp_keep_forward_params
    assert trainer.leagle_selective_checkpoint
    assert not trainer.leagle_ddp_gradient_as_bucket_view
    assert not trainer.leagle_checkpoint_attn_chunks
    assert trainer.leagle_checkpoint_loss_chunks
    assert trainer.profile_freq == 20


def test_leagle_offline_manual_switches_and_group_precedence():
    members = (*SAFE_OPTIONS, *NUMERICAL_OPTIONS, "leagle_candidate_backward_recompute")
    manual = dict.fromkeys((name.upper() for name in members), "0")
    manual.update(
        LEAGLE_SAFE_OPTIMIZATIONS="",
        LEAGLE_NUMERICAL_OPTIMIZATIONS="",
        LEAGLE_REUSE_TRAINING_KV="1",
        LEAGLE_SPARSE_ATTENTION="1",
        LEAGLE_CACHE_ATTENTION_MASKS="1",
        LEAGLE_DDP_BUCKET_CAP_MB="64",
    )
    command, config = _preview("leagle", **manual)
    flat = config.flatten()
    assert flat["leagle_safe_optimizations"] is None
    assert flat["leagle_numerical_optimizations"] is None
    assert flat["leagle_ddp_bucket_cap_mb"] == 64
    for name in members:
        enabled = manual[name.upper()] == "1"
        flag = ("--" if enabled else "--no-") + name.replace("_", "-")
        assert command.count(flag) == 1
        assert flat[name] is enabled

    env = {"LEAGLE_NUMERICAL_OPTIMIZATIONS": "0", "LEAGLE_SPARSE_ATTENTION": "1"}
    assert "takes precedence" in _script("leagle", **env).stderr
    _, off = _preview("leagle", **env)
    assert not off.trainer.leagle_sparse_attention
    assert not off.trainer.leagle_teacher_cache


def test_leagle_offline_resume_inherits_optimization_policy(tmp_path, monkeypatch):
    monkeypatch.delenv("LEAGLE_ASCEND_VECTOR_LOSS", raising=False)
    output = tmp_path.as_posix()
    command, initial = _preview(
        "leagle",
        OUTPUT_DIR=output,
        LEAGLE_ASCEND_VECTOR_LOSS="0",
        LEAGLE_SAFE_OPTIMIZATIONS="0",
        LEAGLE_NUMERICAL_OPTIMIZATIONS="0",
        LEAGLE_ATTN_CHUNK_SIZE="256",
        LEAGLE_TEACHER_CACHE_MB="512",
        LEAGLE_CHECKPOINT_LOSS_CHUNKS="0",
        ACTIVATION_CHECKPOINTING="1",
    )
    assert "LEAGLE_ASCEND_VECTOR_LOSS=0" in command
    checkpoint = tmp_path / "checkpoints"
    checkpoint.mkdir()
    (checkpoint / "run.yaml").write_text(initial.dump_yaml(), encoding="utf-8")
    command, resumed = _preview("leagle", OUTPUT_DIR=output, RESUME="1")
    assert "LEAGLE_ASCEND_VECTOR_LOSS=1" in command
    for key, value in initial.trainer.model_dump().items():
        if key.startswith("leagle_") or key == "activation_checkpointing":
            assert getattr(resumed.trainer, key) == value
    command, override = _preview(
        "leagle",
        OUTPUT_DIR=output,
        RESUME="1",
        LEAGLE_ASCEND_VECTOR_LOSS="0",
        LEAGLE_NUMERICAL_OPTIMIZATIONS="1",
        LEAGLE_CHECKPOINT_LOSS_CHUNKS="1",
        LEAGLE_ATTN_CHUNK_SIZE="1024",
    )
    assert "LEAGLE_ASCEND_VECTOR_LOSS=0" in command
    assert override.trainer.leagle_sparse_attention
    assert override.trainer.leagle_checkpoint_loss_chunks
    assert override.trainer.leagle_attn_chunk_size == 1024
    assert override.trainer.leagle_teacher_cache_mb == 512


def test_leagle_offline_candidate_optimizations_are_opt_in():
    _, config = _preview(
        "leagle",
        CANDIDATE_HEAD="1",
        CANDIDATE_HEAD_TRAIN_STRIDE="4",
        CANDIDATE_HEAD_CHUNK_SIZE="16",
    )
    assert config.draft.candidate_head
    assert config.draft.candidate_head_train_stride == 4
    assert config.draft.candidate_head_chunk_size == 16
    assert config.trainer.leagle_candidate_grad_addmm
    assert config.trainer.leagle_align_candidate_chunks


@pytest.mark.parametrize(
    "name",
    [
        "LEAGLE_ASCEND_VECTOR_LOSS",
        "LEAGLE_SAFE_OPTIMIZATIONS",
        "ACTIVATION_CHECKPOINTING",
        "LEAGLE_CHECKPOINT_ATTN_CHUNKS",
        "LEAGLE_DDP_BUCKET_CAP_MB",
    ],
)
def test_invalid_leagle_offline_options_fail_before_launch(name):
    result = _script("leagle", **{name: "invalid"})
    assert result.returncode == 2
    assert name in result.stderr


@pytest.mark.parametrize("method", ["leagle", "dspark"])
@pytest.mark.parametrize("backend", ["file", "speczip"])
def test_resampled_settings_survive_resume(tmp_path, method, backend):
    root = tmp_path / "new chats"
    cache = root / "hidden_states"
    cache.mkdir(parents=True)
    if backend == "speczip":
        (cache / "speczip.safetensors").touch()
    (root / "ready.json").write_text(json.dumps({"max_seq_len": 3100}))
    output = (tmp_path / "training").as_posix()
    _, config = _preview(method, RESAMPLED_DIR=root.as_posix(), OUTPUT_DIR=output)
    checkpoint = Path(output) / "checkpoints"
    checkpoint.mkdir(parents=True)
    (checkpoint / "run.yaml").write_text(config.dump_yaml(), encoding="utf-8")
    _, resumed = _preview(method, OUTPUT_DIR=output, RESUME="1")
    for run in [config, resumed]:
        flat = run.flatten()
        assert flat["hidden_states_backend"] == backend
        assert flat["hidden_states_path"] == cache.as_posix()
        assert flat["data_path"] == (root / "data").as_posix()
        if method == "leagle":
            assert (
                flat["token_freq_path"] == (root / "data" / "token_freq.pt").as_posix()
            )
        assert flat["total_seq_len"] == 3200
        assert flat["on_missing"] == "raise"


def test_require_complete_resampled_bundle(tmp_path):
    root = tmp_path / "bundle"
    cache = root / "hidden_states"
    cache.mkdir(parents=True)
    Dataset.from_dict({"seq_len": [10, 3100]}).save_to_disk(str(root / "data"))
    for i in range(2):
        (cache / f"hs_{i}.safetensors").touch()
    env = {
        "cwd": tmp_path,
        "MODEL": tmp_path.as_posix(),
        "RESAMPLED_DIR": "bundle",
        "OUTPUT_DIR": "offline",
    }
    result = _script("dspark", preview=False, **env)
    assert result.returncode != 0
    assert "incomplete" in result.stderr
    identity = {
        "model": str(tmp_path.resolve()),
        "target_layer_ids": [1, 9, 17, 25, 33],
    }
    (root / "identity.json").write_text(json.dumps({"identity": identity}))
    (root / "ready.json").write_text(
        json.dumps({"backend": "file", "rows": 2, "max_seq_len": 3100})
    )
    result = _script("dspark", preview=False, **env)
    assert result.returncode == 0, result.stderr
    assert "1 train, 1 validation" in result.stdout
    log = next((tmp_path / "offline" / "logs").glob("*.log"))
    assert "--total-seq-len 3200" in log.read_text()
    result = _script(
        "dspark", preview=False, **{**env, "OUTPUT_DIR": "short"}, SEQ_LENGTH="2048"
    )
    assert result.returncode == 0, result.stderr
    assert "SEQ_LENGTH=2048 truncates" in result.stderr


@pytest.mark.parametrize("method", ["leagle", "dspark"])
def test_prefix_and_custom_cache_survive_resume(method, tmp_path):
    output = (tmp_path / "training run").as_posix()
    command, config = _preview(
        method,
        OUTPUT_DIR=output,
        MAX_SAMPLES="100000",
        TRAIN_NPUS="1,3",
        SPECZIP_CACHE="custom cache",
        DATA_PATH="custom data",
    )
    assert "ASCEND_RT_VISIBLE_DEVICES=1,3" in command
    assert command[command.index("--nproc_per_node") + 1] == "2"
    assert config.data.max_samples == 100000
    checkpoint = Path(output) / "checkpoints"
    checkpoint.mkdir(parents=True)
    (checkpoint / "run.yaml").write_text(config.dump_yaml(), encoding="utf-8")
    _, resumed = _preview(method, OUTPUT_DIR=output, RESUME="1")
    assert not resumed.trainer.no_resume_from_checkpoint
    assert resumed.data.max_samples == 100000
    assert resumed.data.data_path == "custom data"
    assert resumed.flatten()["hidden_states_path"] == "custom cache"
    assert resumed.generation.on_missing == "raise"


@pytest.mark.parametrize(
    "settings",
    [
        {"MAX_SAMPLES": "1"},
        {"TRAIN_NPUS": "1,,3"},
        {"TRAIN_NPUS": "3,3"},
        {"SEQ_LENGTH": "0"},
    ],
)
@pytest.mark.parametrize("method", ["leagle", "dspark"])
def test_invalid_offline_settings(method, settings):
    result = _script(method, **settings)
    assert result.returncode != 0
    assert next(iter(settings)) in result.stderr


@pytest.mark.parametrize("method", ["leagle", "dspark"])
def test_preflight_requires_contiguous_prefix_before_launch(tmp_path, method):
    data, cache, output = (tmp_path / name for name in ("data", "cache", "offline run"))
    Dataset.from_dict({"seq_len": [10] * 20}).save_to_disk(str(data))
    if method == "leagle":
        (data / "token_freq.pt").touch()
    cache.mkdir()
    (cache / "speczip.safetensors").touch()
    for i in (*range(8), 9, 10):
        (cache / f"hs_{i}.safetensors").touch()
    env = {
        "cwd": tmp_path,
        "MODEL": tmp_path.as_posix(),
        "DATA_PATH": data.as_posix(),
        "SPECZIP_CACHE": cache.as_posix(),
        "OUTPUT_DIR": output.name,
        "MAX_SAMPLES": "10",
    }
    missing = _script(method, preview=False, **env)
    assert missing.returncode != 0
    assert "hs_8.safetensors" in missing.stderr
    assert not output.exists()
    (cache / "hs_8.safetensors").touch()
    launched = _script(method, preview=False, **env)
    assert launched.returncode == 0, launched.stderr
    assert "9 train, 1 validation" in launched.stdout
    pid = (output / "logs" / "train.pid").read_text().strip()
    assert pid.isdecimal()
    assert f"Stop trainer: kill {pid}" in launched.stdout.splitlines()
    log = next((output / "logs").glob("*.log"))
    assert "--on-missing raise" in log.read_text()


def test_max_samples_requires_an_arrow_split(capsys):
    args = ["--verifier-name-or-path", "model", "--max-samples", "10"]
    with pytest.raises(SystemExit):
        TrainConfig.resolve([*args, "--legacy-data"])
    assert "--max-samples requires Arrow data" in capsys.readouterr().err
