"""Offline launchers use the original training recipes and only local rows."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from datasets import Dataset

from speculators.train.checkpointer import SingleGPUCheckpointer
from speculators.train.config import TrainConfig
from speculators.train.leagle_optimizations import NUMERICAL_OPTIONS, SAFE_OPTIONS
from tests.standalone.test_qwen4b_bestarch_scripts import BASH, training_arguments
from tests.unit.train.config.test_eagle_train_scripts import launch_args

ROOT = Path(__file__).resolve().parents[4]
RECIPES = ROOT / "examples/train/hs_compression"
TTT_MODES = [(False, False), (True, False), (True, True)]
LEAGLE_MEMORY_SETTINGS = {
    "leagle_attn_chunk_size",
    "leagle_loss_chunk_size",
    "leagle_attention_mask_cache_mb",
    "leagle_teacher_cache_mb",
}
pytestmark = pytest.mark.skipif(not BASH, reason="Bash required for the launchers")


def _script(method, *, preview=True, cwd=ROOT, recipes=RECIPES, **env):
    # Source the actual recipe with inert process launch and networking.
    shell = """
    nohup() { printf '%q ' "$@"; }
    curl() { echo 'unexpected network probe' >&2; exit 99; }
    source "$0"
    wait
    """
    # Empty environment values would still mark shell assignments for export,
    # hiding defaults that the scheduler forgot to pass to its child.
    inherited = os.environ.copy()
    for key in (
        "LR",
        "NUM_WORKERS",
        "PREFETCH_FACTOR",
        "MAX_ANCHORS",
        "SEQ_LENGTH",
        "SLIDING_WINDOW",
        "COPY_PREVIOUS_DECODER",
        "JOINT_ON_GROWTH",
        "INDEPENDENT_HEADS",
        "CANDIDATE_HEAD",
        "CANDIDATE_RERANK",
        "CANDIDATE_HEAD_RANK",
        *(key.upper() for key in LEAGLE_MEMORY_SETTINGS),
    ):
        inherited.pop(key, None)
    return subprocess.run(  # noqa: S603 -- Fixed recipes, no distributed jobs.
        [BASH, "-c", shell, str(recipes / f"train_{method}.sh")],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        env={
            **inherited,
            "PYTHON": Path(sys.executable).as_posix(),
            "DRY_RUN": str(int(preview)),
            "RESUME": "0",
            "INDEPENDENT_DECODERS": "",
            "INDEPENDENT_FUSION": "",
            "LEAGLE_JOINT_TRAINING": "",
            "JOINT_EPOCHS": "",
            "TTT_EPOCHS": "",
            "DRAFT_MODEL": "",
            "RUN_NAME": "",
            "TTT_STEPS": "",
            "TRAIN_NPUS": "",
            "SPECZIP_CACHE": "",
            "RESAMPLED_DIR": "",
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
    expected_loader = (16, 4) if method == "leagle" else (4, 2)
    assert (flat["num_workers"], flat["prefetch_factor"]) == expected_loader
    assert flat["save_path"] == f"./output/qwen3_4b_700k_{method}_offline/checkpoints"
    original = TrainConfig.resolve(
        launch_args("leagle")
        if method == "leagle"
        else training_arguments("train_dspark.sh")
    ).flatten()
    changed = {key for key, value in original.items() if flat.get(key) != value}
    if method == "leagle":
        assert all(flat[key] == 4096 for key in LEAGLE_MEMORY_SETTINGS)
        assert not flat["independent_heads"]
        assert flat["max_anchors"] == 3072
        assert flat["candidate_head"]
        assert not flat["candidate_rerank"]
        assert "--candidate-head-rank" not in command
        assert flat["candidate_head_rank"] is None  # Derived from the decoder width.
        assert not flat["leagle_stream_main_loss"]  # Requires a frozen output head.
        changed -= LEAGLE_MEMORY_SETTINGS | {
            "max_anchors",
            "candidate_head",
            "candidate_rerank",
            "candidate_head_rank",
            "leagle_stream_main_loss",
        }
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


def test_leagle_offline_sliding_window():
    full, cfg = _preview("leagle", NUM_LAYERS="2")
    assert "--sliding-window" not in full
    assert cfg.draft.full_attention_indices == [0, 1]

    swa, cfg = _preview("leagle", NUM_LAYERS="2", SLIDING_WINDOW="1024")
    assert "--full-attention-indices" not in swa
    assert cfg.draft.full_attention_indices == []
    assert cfg.draft.sliding_window == 1024
    assert cfg.loss.ttt_steps == 7
    assert cfg.data.hidden_states_backend == "speczip"

    warm, _ = _preview("leagle", DRAFT_MODEL="existing", SLIDING_WINDOW="1024")
    assert {"--sliding-window", "--full-attention-indices"}.isdisjoint(warm)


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
        "LEAGLE_ASCEND_VECTOR_LOSS=0" in command[: command.index("speculators.train")]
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
        SLIDING_WINDOW="1024",
        LEAGLE_ASCEND_VECTOR_LOSS="1",
        LEAGLE_SAFE_OPTIMIZATIONS="0",
        LEAGLE_NUMERICAL_OPTIMIZATIONS="0",
        LEAGLE_ATTN_CHUNK_SIZE="256",
        LEAGLE_LOSS_CHUNK_SIZE="128",
        LEAGLE_ATTENTION_MASK_CACHE_MB="1024",
        LEAGLE_TEACHER_CACHE_MB="512",
        LEAGLE_CHECKPOINT_LOSS_CHUNKS="0",
        ACTIVATION_CHECKPOINTING="1",
    )
    assert "LEAGLE_ASCEND_VECTOR_LOSS=1" in command
    assert initial.trainer.leagle_attn_chunk_size == 256
    assert initial.trainer.leagle_loss_chunk_size == 128
    assert initial.trainer.leagle_attention_mask_cache_mb == 1024
    assert initial.trainer.leagle_teacher_cache_mb == 512
    checkpoint = tmp_path / "checkpoints"
    checkpoint.mkdir()
    (checkpoint / "run.yaml").write_text(initial.dump_yaml(), encoding="utf-8")
    command, resumed = _preview("leagle", OUTPUT_DIR=output, RESUME="1")
    assert resumed.draft.sliding_window == 1024
    assert resumed.draft.full_attention_indices == []
    assert "LEAGLE_ASCEND_VECTOR_LOSS=0" in command
    for key, value in initial.trainer.model_dump().items():
        if key.startswith("leagle_") or key == "activation_checkpointing":
            assert getattr(resumed.trainer, key) == value
    command, override = _preview(
        "leagle",
        OUTPUT_DIR=output,
        RESUME="1",
        LEAGLE_ASCEND_VECTOR_LOSS="1",
        LEAGLE_NUMERICAL_OPTIMIZATIONS="1",
        LEAGLE_CHECKPOINT_LOSS_CHUNKS="1",
        LEAGLE_ATTN_CHUNK_SIZE="1024",
    )
    assert "LEAGLE_ASCEND_VECTOR_LOSS=1" in command
    assert override.trainer.leagle_sparse_attention
    assert override.trainer.leagle_checkpoint_loss_chunks
    assert override.trainer.leagle_attn_chunk_size == 1024
    assert override.trainer.leagle_teacher_cache_mb == 512


def test_leagle_offline_candidate_optimizations_are_opt_in():
    _, config = _preview(
        "leagle",
        CANDIDATE_HEAD="1",
        CANDIDATE_RERANK="1",
        CANDIDATE_HEAD_TRAIN_STRIDE="4",
        CANDIDATE_HEAD_CHUNK_SIZE="16",
    )
    assert config.draft.candidate_head
    assert config.draft.candidate_head_train_stride == 4
    assert config.draft.candidate_head_chunk_size == 16
    assert config.trainer.leagle_candidate_grad_addmm
    assert config.trainer.leagle_align_candidate_chunks


def test_leagle_head_defaults_do_not_override_existing_weights(tmp_path):
    args, cfg = _preview("leagle", DRAFT_MODEL="older draft")
    assert "--candidate-head" not in args
    assert "--no-candidate-head" not in args
    assert "--no-candidate-rerank" not in args
    assert "--candidate-head-rank" not in args
    assert cfg.draft.from_pretrained == "older draft"
    _, custom = _preview(
        "leagle", CANDIDATE_HEAD_RANK="128", CANDIDATE_RERANK="1", MAX_ANCHORS="512"
    )
    assert custom.draft.candidate_head_rank == 128
    assert custom.draft.candidate_rerank
    assert custom.data.max_anchors == 512

    output = tmp_path.as_posix()
    _, plain = _preview("leagle", OUTPUT_DIR=output, CANDIDATE_HEAD="0")
    path = Path(plain.trainer.save_path)
    path.mkdir(parents=True)
    (path / "run.yaml").write_text(plain.dump_yaml(), encoding="utf-8")
    _, resumed = _preview("leagle", OUTPUT_DIR=output, RESUME="1")
    assert not plain.draft.candidate_head
    assert not resumed.draft.candidate_head


def _ttt_commands(**env):
    result = _script("leagle_ttt", **env)
    assert result.returncode == 0, result.stderr
    for line in result.stdout.splitlines():
        cmd = shlex.split(line)
        yield cmd[cmd.index("speculators.train") + 1 :]


def test_ttt_edited_defaults_reach_every_stage(tmp_path):
    recipe = "train_leagle.sh"
    (tmp_path / recipe).write_bytes((RECIPES / recipe).read_bytes())
    schedule = "train_leagle_ttt.sh"
    source = (RECIPES / schedule).read_text(encoding="utf-8")
    for key, original, edited in [
        ("MAX_ANCHORS", "3072", "1024"),
        ("NUM_WORKERS", "16", "6"),
        ("PREFETCH_FACTOR", "4", "2"),
        ("SEQ_LENGTH", "auto", "6144"),
        ("LEAGLE_LOSS_CHUNK_SIZE", "4096", "2048"),
        ("CANDIDATE_HEAD_RANK", '""', "192"),
        ("LR", "6e-4", "3e-4"),
        ("COPY_PREVIOUS_DECODER", "1", "0"),
        ("JOINT_ON_GROWTH", "1", "0"),
    ]:
        assert source.count(f"    {key}={original}") == 1
        source = source.replace(f"    {key}={original}", f"    {key}={edited}", 1)
    (tmp_path / schedule).write_text(source, encoding="utf-8", newline="\n")
    env = {
        "cwd": tmp_path,
        "recipes": tmp_path,
        "INDEPENDENT_FUSION": "1",
        "JOINT_EPOCHS": "1",
    }
    for overrides in (
        {},
        {
            "MAX_ANCHORS": "512",
            "CANDIDATE_HEAD_RANK": "128",
            "COPY_PREVIOUS_DECODER": "1",
            "JOINT_ON_GROWTH": "1",
        },
    ):
        commands = list(_ttt_commands(**env, **overrides))
        assert len(commands) == 8
        for i, args in enumerate(commands):
            cfg = TrainConfig.resolve(args)
            assert cfg.draft.leagle_joint_training is (i > 0 if overrides else i == 7)
            assert cfg.draft.copy_previous_decoder is (bool(overrides) or i in (0, 7))
            assert cfg.optimizer.lr == 3e-4
            assert cfg.data.max_anchors == (512 if overrides else 1024)
            assert cfg.data.total_seq_len == 6144
            assert (cfg.data.num_workers, cfg.data.prefetch_factor) == (6, 2)
            assert cfg.trainer.leagle_loss_chunk_size == 2048
            if i == 0:
                assert cfg.draft.candidate_head_rank == (128 if overrides else 192)
            elif not overrides:
                assert "--candidate-head-rank" not in args

    for args in _ttt_commands(**env, DRAFT_MODEL="older draft"):
        assert {
            "--candidate-head",
            "--candidate-head-rank",
            "--independent-heads",
            "--no-independent-heads",
        }.isdisjoint(args)


def test_ttt_edited_layout_and_run_name(tmp_path):
    recipe = "train_leagle.sh"
    (tmp_path / recipe).write_bytes((RECIPES / recipe).read_bytes())
    schedule = "train_leagle_ttt.sh"
    source = (RECIPES / schedule).read_text(encoding="utf-8")
    source = source.replace("RUN_NAME=qwen3_4b_700k_leagle_ttt1_7", "RUN_NAME=trial")
    source = source.replace("INDEPENDENT_HEADS=1", "INDEPENDENT_HEADS=0", 1)
    (tmp_path / schedule).write_text(source, encoding="utf-8", newline="\n")
    env = {"cwd": tmp_path, "recipes": tmp_path, "EPOCHS": "2"}
    cfg = TrainConfig.resolve(next(_ttt_commands(**env)))
    assert cfg.draft.independent_decoders
    assert cfg.draft.independent_fusion
    assert not cfg.draft.independent_heads
    assert cfg.trainer.epochs == 2
    assert cfg.trainer.save_path == "./output/trial/ttt_1/checkpoints"

    command = next(
        _ttt_commands(**env, RUN_NAME="override", INDEPENDENT_HEADS="1", TTT_EPOCHS="3")
    )
    cfg = TrainConfig.resolve(command)
    assert cfg.draft.independent_heads
    assert cfg.trainer.epochs == 3
    assert cfg.trainer.save_path == "./output/override/ttt_1/checkpoints"


@pytest.mark.parametrize(
    ("settings", "layout"),
    [
        ({}, (True, True, True)),
        ({"INDEPENDENT_DECODERS": "0"}, (False, False, False)),
        ({"INDEPENDENT_DECODERS": "1"}, (True, False, False)),
        ({"INDEPENDENT_FUSION": "0"}, (False, False, False)),
        ({"INDEPENDENT_HEADS": "0"}, (True, True, False)),
        ({"CANDIDATE_HEAD": "0"}, (True, True, False)),
    ],
)
def test_ttt_head_layout_defaults(tmp_path, settings, layout):
    commands = list(_ttt_commands(cwd=tmp_path, **settings))
    assert len(commands) == 7
    for args in commands:
        assert "--candidate-head-rank" not in args
        draft = TrainConfig.resolve(args).draft
        assert draft.copy_previous_decoder
        assert (
            draft.independent_decoders,
            draft.independent_fusion,
            draft.independent_heads,
        ) == layout


def test_independent_heads_explicit_warm_start():
    env = {"DRAFT_MODEL": "one step", "INDEPENDENT_FUSION": "1"}
    args, _ = _preview("leagle", **env)
    assert {"--independent-heads", "--no-independent-heads"}.isdisjoint(args)
    args, cfg = _preview("leagle", **env, INDEPENDENT_HEADS="1", TTT_STEPS="2")
    assert cfg.draft.independent_heads
    assert cfg.trainer.no_resume_from_checkpoint
    assert "--candidate-head-rank" not in args
    args, _ = _preview("leagle", **env, INDEPENDENT_HEADS="0")
    assert "--no-independent-heads" in args


def test_copy_previous_decoder_single_stage():
    env = {"DRAFT_MODEL": "one step", "INDEPENDENT_FUSION": "1"}
    _, cfg = _preview("leagle", **env, TTT_STEPS="2")
    assert cfg.draft.copy_previous_decoder
    args, cfg = _preview("leagle", **env, TTT_STEPS="2", COPY_PREVIOUS_DECODER="0")
    assert "--no-copy-previous-decoder" in args
    assert not cfg.draft.copy_previous_decoder
    args, _ = _preview("leagle", **env, TTT_STEPS="1", COPY_PREVIOUS_DECODER="0")
    assert "--no-copy-previous-decoder" not in args


@pytest.mark.parametrize(("independent", "fusion"), TTT_MODES)
def test_leagle_ttt_handoff_and_config_roundtrip(tmp_path, independent, fusion):
    root = tmp_path / "progressive run"
    epochs = [2, 1, 1, 1, 1, 1, 3]
    commands = list(
        _ttt_commands(
            OUTPUT_DIR=root.as_posix(),
            TTT_EPOCHS=",".join(map(str, epochs)),
            INDEPENDENT_DECODERS=str(int(independent)),
            INDEPENDENT_FUSION=str(int(fusion)),
            COPY_PREVIOUS_DECODER="0",
            MAX_SAMPLES="100000",
            CANDIDATE_HEAD="1",
            CANDIDATE_RERANK="0",
            CANDIDATE_HEAD_RANK="320",
            SEQ_LENGTH="6144",
            MAX_ANCHORS="1024",
        )
    )
    assert not root.exists()
    previous = ""
    for i, (args, count) in enumerate(zip(commands, epochs, strict=True), 1):
        cfg = TrainConfig.resolve(args)
        assert cfg.loss.ttt_steps == i
        assert cfg.draft.leagle_joint_training is (independent and i > 1)
        assert cfg.draft.copy_previous_decoder is (not independent or i == 1)
        assert cfg.optimizer.lr == 6e-4
        assert (cfg.data.num_workers, cfg.data.prefetch_factor) == (16, 4)
        assert cfg.draft.independent_decoders is independent
        assert cfg.draft.independent_fusion is fusion
        assert cfg.draft.independent_heads is fusion
        assert args.count("--independent-decoders") == int(independent)
        assert args.count("--no-independent-decoders") == int(not independent and i > 1)
        assert args.count("--independent-fusion") == int(fusion)
        assert args.count("--no-independent-fusion") == int(
            independent and not fusion and i > 1
        )
        assert cfg.draft.leagle_block_size == 1
        assert cfg.trainer.epochs == count
        assert cfg.trainer.no_resume_from_checkpoint
        assert cfg.draft.from_pretrained == previous
        assert cfg.draft.candidate_head
        assert not cfg.draft.candidate_rerank
        assert cfg.draft.candidate_head_rank == 320
        assert cfg.data.max_samples == 100000
        assert cfg.data.max_anchors == 1024
        assert cfg.data.total_seq_len == 6144
        assert cfg.generation.on_missing == "raise"
        assert cfg.flatten()["target_layer_ids"] == [1, 9, 17, 25, 33]
        assert ("--num-layers" in args) == (i == 1)
        if i > 1:
            assert {"--draft-vocab-size", "--token-freq-path"}.isdisjoint(args)
        path = root / f"ttt_{i}" / "checkpoints"
        assert Path(cfg.trainer.save_path) == path
        path.mkdir(parents=True)
        manifest = path / "run.yaml"
        manifest.write_text(cfg.dump_yaml(), encoding="utf-8")
        restored = TrainConfig.resolve(["--config", str(manifest)])
        assert restored.flatten() == cfg.flatten()
        previous = (path / str(count - 1)).as_posix()


@pytest.mark.parametrize("fusion", [False, True])
def test_joint_stage_preserves_horizon_and_base_lr(tmp_path, fusion):
    commands = list(
        _ttt_commands(
            OUTPUT_DIR=tmp_path.as_posix(),
            TTT_EPOCHS="1,1,1,1,1,1,3",
            JOINT_ON_GROWTH="0",
            JOINT_EPOCHS="2",
            LEAGLE_JOINT_TRAINING="1",  # Must never leak into stages 1 through 7.
            INDEPENDENT_DECODERS="1",
            INDEPENDENT_FUSION=str(int(fusion)),
            LR="3e-4",
            NUM_WORKERS="8",
            PREFETCH_FACTOR="3",
        )
    )
    assert len(commands) == 8
    for i, args in enumerate(commands, 1):
        cfg = TrainConfig.resolve(args)
        assert cfg.loss.ttt_steps == min(i, 7)
        assert cfg.draft.leagle_joint_training is (i == 8)
        assert args.count("--leagle-joint-training") == int(i == 8)
        assert cfg.draft.independent_decoders
        assert cfg.draft.independent_fusion is fusion
        assert cfg.draft.independent_heads is fusion
        assert cfg.optimizer.lr == 3e-4
        assert (cfg.data.num_workers, cfg.data.prefetch_factor) == (8, 3)
    joint = tmp_path / "ttt_7_joint"
    assert cfg.trainer.epochs == 2
    assert cfg.trainer.no_resume_from_checkpoint
    assert Path(cfg.draft.from_pretrained) == tmp_path / "ttt_7/checkpoints/2"
    assert Path(cfg.trainer.save_path) == joint / "checkpoints"
    assert Path(cfg.logging.log_dir) == joint / "tensorboard"
    assert cfg.logging.run_name.endswith("_ttt_7_joint")


def test_leagle_direct_joint_stage_defaults():
    _, cfg = _preview(
        "leagle",
        INDEPENDENT_FUSION="1",
        LEAGLE_JOINT_TRAINING="1",
        DRAFT_MODEL="trained checkpoint",
    )
    assert cfg.draft.leagle_joint_training
    assert cfg.optimizer.lr == 6e-4
    assert cfg.loss.ttt_steps == 7
    assert cfg.draft.from_pretrained == "trained checkpoint"
    assert cfg.trainer.save_path.endswith("_independent_full_joint/checkpoints")


@pytest.mark.parametrize(
    ("method", "settings", "message"),
    [
        ("leagle", {"COPY_PREVIOUS_DECODER": "2"}, "COPY_PREVIOUS_DECODER"),
        ("leagle_ttt", {"COPY_PREVIOUS_DECODER": "-1"}, "COPY_PREVIOUS_DECODER"),
        ("leagle_ttt", {"JOINT_ON_GROWTH": "2"}, "JOINT_ON_GROWTH"),
        ("leagle_ttt", {"JOINT_EPOCHS": "-1"}, "JOINT_EPOCHS"),
        (
            "leagle_ttt",
            {"INDEPENDENT_DECODERS": "0", "JOINT_EPOCHS": "1"},
            "requires independent decoders",
        ),
        ("leagle", {"LEAGLE_JOINT_TRAINING": "1"}, "requires independent decoders"),
    ],
)
def test_leagle_joint_rejects_invalid_schedule(method, settings, message):
    result = _script(method, **settings)
    assert result.returncode == 2
    assert message in result.stderr
    assert not result.stdout


@pytest.mark.parametrize("fusion", [False, True])
def test_independent_leagle_default_output_names(tmp_path, fusion):
    switch = "INDEPENDENT_FUSION" if fusion else "INDEPENDENT_DECODERS"
    suffix = "_independent_full" if fusion else "_independent"
    env = {"cwd": tmp_path, switch: "1"}
    _, cfg = _preview("leagle", **env)
    assert cfg.loss.ttt_steps == 1
    assert cfg.draft.independent_decoders
    assert cfg.draft.independent_fusion is fusion
    assert cfg.draft.independent_heads is fusion
    assert cfg.trainer.save_path == (
        f"./output/qwen3_4b_700k_leagle_offline{suffix}/checkpoints"
    )
    args = next(_ttt_commands(**env))
    cfg = TrainConfig.resolve(args)
    assert cfg.draft.independent_decoders
    assert cfg.draft.independent_fusion is fusion
    assert cfg.logging.run_name == "qwen3_4b_700k_leagle_ttt1_7_ttt_1"
    assert cfg.trainer.save_path == (
        "./output/qwen3_4b_700k_leagle_ttt1_7/ttt_1/checkpoints"
    )


@pytest.mark.parametrize("method", ["leagle", "leagle_ttt"])
def test_fusion_requires_independent_decoders(method):
    result = _script(method, INDEPENDENT_FUSION="1", INDEPENDENT_DECODERS="0")
    assert result.returncode == 2
    assert "INDEPENDENT_FUSION=1 requires INDEPENDENT_DECODERS=1" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"INDEPENDENT_DECODERS": "2"}, "INDEPENDENT_DECODERS"),
        ({"INDEPENDENT_FUSION": "2"}, "INDEPENDENT_FUSION"),
        ({"INDEPENDENT_HEADS": "2"}, "INDEPENDENT_HEADS"),
        ({"INDEPENDENT_HEADS": "1", "CANDIDATE_HEAD": "0"}, "CANDIDATE_HEAD=1"),
        (
            {"INDEPENDENT_HEADS": "1", "INDEPENDENT_DECODERS": "0"},
            "INDEPENDENT_DECODERS=1",
        ),
        ({"LEAGLE_JOINT_TRAINING": "2"}, "LEAGLE_JOINT_TRAINING"),
        ({"LEAGLE_JOINT_TRAINING": "1"}, "requires DRAFT_MODEL"),
        ({"LEAGLE_JOINT_TRAINING": "1", "DRAFT_MODEL": "one"}, "TTT_STEPS"),
        ({"TTT_STEPS": "3", "DRAFT_MODEL": ""}, "TTT_STEPS=1"),
        ({"LEAGLE_BLOCK_SIZE": "2"}, "LEAGLE_BLOCK_SIZE=1"),
        ({"CANDIDATE_HEAD": "1", "CANDIDATE_RERANK": "1"}, "CANDIDATE_RERANK=0"),
        ({"LEAGLE_LOOP_HS_LOSS": "1"}, "LEAGLE_LOOP_HS_LOSS=0"),
    ],
)
def test_independent_ttt_rejects_incompatible_options(settings, message):
    env = {"INDEPENDENT_DECODERS": "1", "TTT_STEPS": "1", **settings}
    result = _script("leagle", **env)
    assert result.returncode == 2
    assert message in result.stderr
    assert not result.stdout


def _save_ttt_stage(args, *, finalized):
    cfg = TrainConfig.resolve(args)
    path = Path(cfg.trainer.save_path)
    path.mkdir(parents=True)
    (path / "run.yaml").write_text(cfg.dump_yaml(), encoding="utf-8")
    saved = SingleGPUCheckpointer(path)
    state = {
        "epoch": 0,
        "local_step": 0,
        "global_step": 12,
        "epoch_complete": True,
        "epoch_finalized": False,
    }
    if cfg.draft.leagle_joint_training:
        state["leagle_joint_training"] = True
    with saved.checkpoint_transaction(0, has_scheduler=False):
        dest = saved.path / "0"
        model = {}
        if cfg.draft.independent_decoders:
            model = {
                "independent_decoders": True,
                "num_step_decoders": cfg.loss.ttt_steps,
            }
        if cfg.draft.independent_fusion:
            model["independent_fusion"] = True
        if cfg.draft.independent_heads:
            model["independent_heads"] = True
        (dest / "config.json").write_text(json.dumps(model))
        for name in ("model.safetensors", "optimizer_state_dict.pt"):
            (dest / name).write_bytes(b"{}")
        (dest / "training_state.json").write_text(json.dumps(state))
    if finalized:
        saved.mark_epoch_finalized(0, 12)


def test_joint_stage_can_be_appended_and_resumed(tmp_path):
    env = {
        "OUTPUT_DIR": (tmp_path / "joint run").as_posix(),
        "TTT_EPOCHS": "1",
        "INDEPENDENT_FUSION": "1",
    }
    for args in _ttt_commands(**env, LR="2e-4", CANDIDATE_HEAD="0"):
        # Older run.yaml files omitted the new head-layout field.
        _save_ttt_stage(
            [a for a in args if a != "--no-independent-heads"], finalized=True
        )

    env.update(RESUME="1", JOINT_EPOCHS="1")
    (appended,) = _ttt_commands(**env)
    cfg = TrainConfig.resolve(appended)
    assert "--candidate-head" not in appended
    assert "--candidate-head-rank" not in appended
    assert cfg.draft.leagle_joint_training
    assert not cfg.draft.independent_heads
    assert cfg.trainer.no_resume_from_checkpoint
    assert cfg.optimizer.lr == 2e-4
    assert cfg.draft.from_pretrained.endswith("/ttt_7/checkpoints/0")
    _save_ttt_stage(appended, finalized=False)
    (resumed,) = _ttt_commands(**env)
    restored = TrainConfig.resolve(resumed)
    assert not restored.trainer.no_resume_from_checkpoint
    assert restored.draft.leagle_joint_training
    assert restored.optimizer.lr == cfg.optimizer.lr
    assert restored.trainer.save_path == cfg.trainer.save_path


def test_ttt_switch_growth_policy_only_between_stages(tmp_path):
    env = {"OUTPUT_DIR": tmp_path.as_posix(), "TTT_EPOCHS": "1"}
    old = list(_ttt_commands(**env, JOINT_ON_GROWTH="0"))
    _save_ttt_stage(old[0], finalized=True)
    _save_ttt_stage(old[1], finalized=False)

    result = _script("leagle_ttt", **env, RESUME="1")
    assert result.returncode != 0
    assert "JOINT_ON_GROWTH=0" in result.stderr
    assert not result.stdout

    SingleGPUCheckpointer(tmp_path / "ttt_2/checkpoints").mark_epoch_finalized(0, 12)
    remaining = list(_ttt_commands(**env, RESUME="1"))
    assert len(remaining) == 5
    first = TrainConfig.resolve(remaining[0])
    assert first.draft.from_pretrained.endswith("/ttt_2/checkpoints/0")
    assert first.loss.ttt_steps == 3
    assert first.trainer.no_resume_from_checkpoint
    assert first.draft.leagle_joint_training


@pytest.mark.parametrize(("independent", "fusion"), TTT_MODES)
def test_leagle_ttt_resume_skips_only_finalized_epochs(tmp_path, independent, fusion):
    root = tmp_path / "stages"
    env = {
        "OUTPUT_DIR": root.as_posix(),
        "TTT_EPOCHS": "1",
        "INDEPENDENT_DECODERS": str(int(independent)),
        "INDEPENDENT_FUSION": str(int(fusion)),
    }
    commands = list(_ttt_commands(**env))
    _save_ttt_stage(commands[0], finalized=True)
    # A changed initialization policy applies only to future stages.
    if independent:
        commands[1].append("--no-copy-previous-decoder")
    _save_ttt_stage(commands[1], finalized=False)

    resumed = list(_ttt_commands(**env, RESUME="1"))
    assert len(resumed) == 6
    assert "--resume-from-checkpoint" in resumed[0]
    assert {"--copy-previous-decoder", "--no-copy-previous-decoder"}.isdisjoint(
        resumed[0]
    )
    cfg = TrainConfig.resolve(resumed[0])
    assert cfg.loss.ttt_steps == 2
    assert cfg.draft.copy_previous_decoder is (not independent)
    assert cfg.draft.leagle_joint_training is independent
    assert cfg.draft.independent_decoders is independent
    assert cfg.draft.independent_fusion is fusion
    assert cfg.draft.independent_heads is fusion
    assert resumed[1:] == commands[2:]

    if fusion:
        result = _script("leagle_ttt", **env, RESUME="1", INDEPENDENT_HEADS="0")
        assert result.returncode != 0
        assert "INDEPENDENT_HEADS conflicts" in result.stderr
        assert not result.stdout

        # A full run must not advance past a decoder-only checkpoint.
        first = root / "ttt_1" / "checkpoints" / "0" / "config.json"
        first.write_text(json.dumps({"independent_decoders": True}))
        result = _script("leagle_ttt", **env, RESUME="1")
        assert result.returncode != 0
        assert "Decoder layout" in result.stderr
        assert not result.stdout

    switch = "INDEPENDENT_FUSION" if fusion else "INDEPENDENT_DECODERS"
    env[switch] = "0" if env[switch] == "1" else "1"
    result = _script("leagle_ttt", **env, RESUME="1")
    assert result.returncode != 0
    assert f"{switch} conflicts" in result.stderr
    assert not result.stdout


def test_leagle_offline_resume_rejects_changed_fusion(tmp_path):
    env = {"OUTPUT_DIR": tmp_path.as_posix(), "INDEPENDENT_DECODERS": "1"}
    _, cfg = _preview("leagle", **env)
    path = Path(cfg.trainer.save_path)
    (path / "0").mkdir(parents=True)
    (path / "run.yaml").write_text(cfg.dump_yaml(), encoding="utf-8")
    (path / "0" / "training_state.json").write_text("{}")
    result = _script("leagle", **env, preview=False, RESUME="1", INDEPENDENT_FUSION="1")
    assert result.returncode != 0
    assert "INDEPENDENT_FUSION conflicts" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize("counts", ["0", "1,2", "1,1,1,1,1,1,0", "1,1,1,1,1,1,1,1"])
def test_leagle_ttt_invalid_schedule(counts):
    result = _script("leagle_ttt", TTT_EPOCHS=counts)
    assert result.returncode == 2
    assert "TTT_EPOCHS" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize(
    "name",
    [
        "SLIDING_WINDOW",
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
