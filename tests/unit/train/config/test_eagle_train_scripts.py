"""Exercise the actual two launch scripts through their model-free dry run."""

import os
import runpy
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from speculators.models.dspark.core import DSparkDraftModel
from speculators.models.leagle import LEagleDraftModel
from speculators.train.config import TrainConfig
from tests.standalone.test_qwen4b_bestarch_scripts import run_shell, training_arguments

ROOT = Path(__file__).resolve().parents[4]
BASH = shutil.which("bash") or "C:/Program Files/Git/bin/bash.exe"


def launch_command(algorithm, **overrides):
    if not Path(BASH).is_file():
        pytest.skip("bash unavailable")
    result = subprocess.run(  # noqa: S603 -- Repository script in non-executing mode.
        [BASH, str(ROOT / f"examples/train/{algorithm}_qwen3_4b_700k/train.sh")],
        cwd=ROOT,
        env={**os.environ, "DRY_RUN": "1", **overrides},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return shlex.split(result.stdout)


def launch_args(algorithm, **overrides):
    command = launch_command(algorithm, **overrides)
    return command[command.index("speculators.train") + 1 :]


def test_leagle_anchor_budget_reloads_or_overrides_saved_recipe(tmp_path):
    config = TrainConfig.resolve(launch_args("leagle", MODEL="model", MAX_ANCHORS="32"))
    assert config.data.max_anchors == 32
    path = tmp_path / "checkpoints"
    path.mkdir()
    (path / "run.yaml").write_text(config.dump_yaml())
    resume = {"RESUME": "1", "OUTPUT_DIR": tmp_path.as_posix()}
    assert TrainConfig.resolve(launch_args("leagle", **resume)).data.max_anchors == 32
    full = TrainConfig.resolve(launch_args("leagle", **resume, MAX_ANCHORS="0"))
    assert full.data.max_anchors == 0


def test_leagle_latent_rollout_launcher_inherits_saved_recipe(tmp_path):
    flags = launch_args("leagle", MODEL="model", LEAGLE_LATENT_ROLLOUT="1")
    cfg = TrainConfig.resolve(flags)
    assert cfg.draft.leagle_latent_rollout
    assert cfg.loss.ttt_steps == 7
    assert "_r1_latent_fullvocab" in str(cfg.trainer.save_path)
    server = ROOT / "examples/train/leagle_qwen3_4b_700k/server.sh"
    settings = server.read_text().split("# ============ Launch ============")[0]
    result = run_shell(
        f'LEAGLE_LATENT_ROLLOUT=1\n{settings}\nprintf "%s" "$HIDDEN_STATES_PATH"\n'
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == cfg.flatten()["hidden_states_path"]
    path = tmp_path / "checkpoints"
    path.mkdir()
    (path / "run.yaml").write_text(cfg.dump_yaml())
    flags = launch_args("leagle", RESUME="1", OUTPUT_DIR=tmp_path.as_posix())
    assert TrainConfig.resolve(flags).draft.leagle_latent_rollout


def test_leagle_feedback_launcher_starts_from_ar_and_pairs_server_path():
    flags = launch_args(
        "leagle",
        MODEL="model",
        DRAFT_MODEL="ar-draft",
        LEAGLE_LATENT_FEEDBACK="distilled",
        LEAGLE_FEEDBACK_RANK="12",
        LEAGLE_FEEDBACK_TOP_K="4",
        LEAGLE_FEEDBACK_LOSS_WEIGHT="0.5",
    )
    cfg = TrainConfig.resolve(flags)
    assert cfg.draft.from_pretrained == "ar-draft"
    assert cfg.draft.leagle_latent_feedback == "distilled"
    assert cfg.draft.leagle_latent_rollout
    assert cfg.draft.leagle_feedback_rank == 12
    assert cfg.loss.leagle_feedback_top_k == 4
    assert cfg.loss.leagle_feedback_loss_weight == 0.5
    server = ROOT / "examples/train/leagle_qwen3_4b_700k/server.sh"
    settings = server.read_text().split("# ============ Launch ============")[0]
    result = run_shell(
        f"LEAGLE_LATENT_FEEDBACK=distilled\n{settings}\n"
        'printf "%s" "$HIDDEN_STATES_PATH"\n'
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == cfg.flatten()["hidden_states_path"]


@pytest.mark.parametrize("rerank", ["0", "1"])
def test_candidate_head_train_switch_reaches_model_config_and_resume(tmp_path, rerank):
    flags = launch_args(
        "leagle",
        MODEL="model",
        CANDIDATE_HEAD="1",
        CANDIDATE_RERANK=rerank,
        CANDIDATE_HEAD_RANK="64",
        CANDIDATE_TOP_K="32",
        CANDIDATE_HEAD_LOSS_WEIGHT="0.5",
        CANDIDATE_HEAD_CHUNK_SIZE="16",
    )
    config = TrainConfig.resolve(flags)
    assert config.draft.candidate_head
    assert config.draft.candidate_rerank is (rerank == "1")
    assert config.draft.candidate_head_rank == 64
    assert config.draft.candidate_head_top_k == 32
    assert config.draft.candidate_head_loss_weight == 0.5
    assert config.draft.candidate_head_chunk_size == 16
    path = tmp_path / "checkpoints"
    path.mkdir()
    (path / "run.yaml").write_text(config.dump_yaml())
    resumed = TrainConfig.resolve(
        launch_args(
            "leagle",
            MODEL="model",
            RESUME="1",
            OUTPUT_DIR=tmp_path.as_posix(),
            CANDIDATE_HEAD="0",
        )
    )
    assert resumed.draft.candidate_head
    assert resumed.draft.candidate_rerank is (rerank == "1")
    assert resumed.draft.candidate_head_rank == 64
    assert resumed.draft.candidate_head_loss_weight == 0.5


def test_eagle_script_ignores_leagle_candidate_environment():
    config = TrainConfig.resolve(
        launch_args("eagle3", MODEL="model", CANDIDATE_HEAD="1")
    )
    assert not config.draft.candidate_head


def test_candidate_training_stride_new_run_resume_and_explicit_override(tmp_path):
    config = TrainConfig.resolve(
        launch_args(
            "leagle", MODEL="model", CANDIDATE_HEAD="1", CANDIDATE_HEAD_TRAIN_STRIDE="8"
        )
    )
    assert config.draft.candidate_head_train_stride == 8
    path = tmp_path / "checkpoints"
    path.mkdir()
    (path / "run.yaml").write_text(config.dump_yaml())
    for override, expected in (("", 8), ("1", 1), ("16", 16)):
        resumed = TrainConfig.resolve(
            launch_args(
                "leagle",
                RESUME="1",
                OUTPUT_DIR=tmp_path.as_posix(),
                CANDIDATE_HEAD_TRAIN_STRIDE=override,
            )
        )
        assert resumed.draft.candidate_head_train_stride == expected
        assert resumed.draft.candidate_head
        assert resumed.draft.candidate_rerank


def test_leagle_master_script_switches_and_resume(tmp_path):
    config = TrainConfig.resolve(
        launch_args(
            "leagle",
            MODEL="model",
            CANDIDATE_HEAD="1",
            LEAGLE_SAFE_OPTIMIZATIONS="1",
            LEAGLE_NUMERICAL_OPTIMIZATIONS="1",
        )
    )
    assert config.trainer.leagle_teacher_cache
    assert config.trainer.leagle_sparse_attention
    assert config.trainer.leagle_candidate_grad_addmm
    path = tmp_path / "checkpoints"
    path.mkdir()
    (path / "run.yaml").write_text(config.dump_yaml())
    inherited = TrainConfig.resolve(
        launch_args(
            "leagle",
            RESUME="1",
            OUTPUT_DIR=tmp_path.as_posix(),
        )
    )
    for name, value in config.trainer.model_dump().items():
        if name.startswith("leagle_"):
            assert getattr(inherited.trainer, name) == value
    assert not inherited.trainer.no_resume_from_checkpoint
    off = TrainConfig.resolve(
        launch_args(
            "leagle",
            RESUME="1",
            OUTPUT_DIR=tmp_path.as_posix(),
            LEAGLE_NUMERICAL_OPTIMIZATIONS="0",
            LEAGLE_SPARSE_ATTENTION="1",
        )
    )
    assert off.trainer.leagle_safe_optimizations
    assert not off.trainer.leagle_sparse_attention
    assert not off.trainer.leagle_teacher_cache
    assert off.trainer.leagle_candidate_backward_recompute
    assert off.trainer.leagle_share_output_head


def test_eagle_script_ignores_leagle_optimization_masters():
    config = TrainConfig.resolve(
        launch_args(
            "eagle3",
            MODEL="model",
            LEAGLE_SAFE_OPTIMIZATIONS="1",
            LEAGLE_NUMERICAL_OPTIMIZATIONS="1",
        )
    )
    assert config.trainer.leagle_safe_optimizations is None
    assert config.trainer.leagle_numerical_optimizations is None


def test_ddp_script_options_and_resume(tmp_path):
    flags = ("LEAGLE_DDP_GRADIENT_AS_BUCKET_VIEW", "LEAGLE_DDP_BATCHED_GRAD_COPY")
    config = TrainConfig.resolve(
        launch_args(
            "leagle",
            MODEL="model",
            FSDP_SHARD="0",
            **dict.fromkeys(flags, "1"),
            LEAGLE_TEACHER_CACHE="1",
            LEAGLE_CACHE_TEACHER_INDICES="1",
            LEAGLE_DDP_BUCKET_CAP_MB="64",
        )
    )
    assert all(config.flatten()[name.lower()] for name in flags)
    assert config.trainer.leagle_cache_teacher_indices
    assert config.trainer.leagle_ddp_bucket_cap_mb == 64
    path = tmp_path / "checkpoints"
    path.mkdir()
    (path / "run.yaml").write_text(config.dump_yaml())
    resumed = TrainConfig.resolve(
        launch_args("leagle", RESUME="1", OUTPUT_DIR=tmp_path.as_posix())
    )
    assert resumed.trainer.leagle_ddp_bucket_cap_mb == 64
    assert resumed.trainer.leagle_cache_teacher_indices
    assert all(resumed.flatten()[name.lower()] for name in flags)
    overridden = TrainConfig.resolve(
        launch_args(
            "leagle",
            RESUME="1",
            OUTPUT_DIR=tmp_path.as_posix(),
            **dict.fromkeys(flags, "0"),
            LEAGLE_CACHE_TEACHER_INDICES="0",
            LEAGLE_DDP_BUCKET_CAP_MB="32",
        )
    )
    assert overridden.trainer.leagle_ddp_bucket_cap_mb == 32
    # The masters enable their eligible members even with individual switches off.
    assert overridden.trainer.leagle_cache_teacher_indices
    assert all(overridden.flatten()[name.lower()] for name in flags)


def test_leagle_script_reapplies_optimization_defaults_on_resume(tmp_path):
    sizes = {
        "LEAGLE_LOSS_CHUNK_SIZE": "2048",
        "LEAGLE_ATTN_CHUNK_SIZE": "2048",
        "LEAGLE_TEACHER_CACHE_MB": "4096",
        "LEAGLE_ATTENTION_MASK_CACHE_MB": "2048",
    }
    original_sizes = {
        "LEAGLE_LOSS_CHUNK_SIZE": "256",
        "LEAGLE_ATTN_CHUNK_SIZE": "64",
        "LEAGLE_TEACHER_CACHE_MB": "512",
        "LEAGLE_ATTENTION_MASK_CACHE_MB": "7",
    }
    original = TrainConfig.resolve(
        launch_args(
            "leagle",
            MODEL="model",
            LEAGLE_SAFE_OPTIMIZATIONS="0",
            LEAGLE_NUMERICAL_OPTIMIZATIONS="0",
            **original_sizes,
        )
    )
    assert not original.trainer.leagle_safe_optimizations
    assert not original.trainer.leagle_numerical_optimizations
    for name, value in original_sizes.items():
        assert getattr(original.trainer, name.lower()) == int(value)
    path = tmp_path / "checkpoints"
    path.mkdir()
    (path / "run.yaml").write_text(original.dump_yaml())
    for env in ({"MODEL": "model"}, {"RESUME": "1", "OUTPUT_DIR": tmp_path.as_posix()}):
        trainer = TrainConfig.resolve(launch_args("leagle", **env)).trainer
        assert trainer.leagle_safe_optimizations
        assert trainer.leagle_numerical_optimizations
        assert trainer.leagle_chunked_loss
        assert trainer.leagle_sparse_attention
        assert trainer.leagle_teacher_cache
        assert trainer.leagle_cache_attention_masks
        assert not trainer.leagle_selective_checkpoint
        assert not trainer.leagle_candidate_grad_addmm
        for name, value in sizes.items():
            assert getattr(trainer, name.lower()) == int(value)


@pytest.mark.parametrize("algorithm", ["eagle3", "leagle"])
def test_default_recipes_resolve_without_changing_training_budget(algorithm):
    flags = launch_args(algorithm, MODEL="model")
    args = TrainConfig.resolve(flags).flatten()
    assert args["optimizer"] == "adamw"
    assert args["lr"] == 6e-4
    assert not any(flag.startswith("--muon-") for flag in flags)
    assert args["weight_decay"] == 0.0
    assert args["adam_beta1"] == 0.9
    assert args["epochs"] == 5
    assert args["ttt_steps"] == 7
    assert args["log_freq"] == (10 if algorithm == "leagle" else 1)
    assert args["num_layers"] == args["num_loops"] == 1
    assert args["draft_vocab_size"] == 151936
    assert args["target_layer_ids"] == (
        [2, 18, 33] if algorithm == "eagle3" else [1, 9, 17, 25, 33]
    )
    assert args["full_attention_indices"] == [0]
    assert args["training_recipe"] == "upstream"  # Retain size-keyed vocab caches.
    assert not args["fsdp_shard"]
    assert not args["activation_checkpointing"]
    if algorithm == "eagle3":
        assert args["adam_beta2"] == 0.95
        assert args["max_grad_norm"] == 0.5
        assert args["loss_fn"] == "kl_div"
        assert args["loss_implementation"] == "eager"
        assert args["scheduler_type"] == "linear"
        assert args["scheduler_warmup_ratio"] == 0.015
    else:
        dspark = TrainConfig.resolve(training_arguments("train_dspark.sh")).flatten()
        for key in (
            "optimizer",
            "lr",
            "weight_decay",
            "adam_beta1",
            "adam_beta2",
            "max_grad_norm",
            "loss_fn",
            "loss_implementation",
            "scheduler_type",
            "scheduler_warmup_ratio",
            "scheduler_total_steps",
            "scheduler_warmup_steps",
            "scheduler_num_cosine_cycles",
            "noise_std",
            "train_data_ratio",
            "total_seq_len",
            "max_anchors",
        ):
            assert args[key] == dspark[key], key
        # Explicit legacy CE/TV must reach the model despite upstream data handling.
        leagle_train, _ = LEagleDraftModel.get_trainer_kwargs(**args)
        dspark_train, _ = DSparkDraftModel.get_trainer_kwargs(**dspark)
        assert leagle_train["loss_config"] == dspark_train["loss_config"]


@pytest.mark.parametrize("algorithm", ["eagle3", "leagle"])
def test_script_memory_retention_and_loss_overrides(algorithm):
    flags = launch_args(
        algorithm,
        MODEL="model",
        NUM_LAYERS="2",
        NUM_LOOPS="3",
        LR="0.00003",
        ADAM_BETA1="0.85",
        ADAM_BETA2="0.98",
        MAX_GRAD_NORM="0.3",
        DRAFT_VOCAB_SIZE="32000",
        LOSS_FN="tv",
        FSDP_SHARD="1",
        ACTIVATION_CHECKPOINTING="1",
    )
    args = TrainConfig.resolve(flags).flatten()
    assert args["fsdp_shard"]
    assert args["activation_checkpointing"]
    assert not args["save_best"]
    assert args["checkpoint_freq"] == 1
    assert args["epochs"] == 5
    assert args["lr"] == 0.00003
    assert args["adam_beta1"] == 0.85
    assert args["adam_beta2"] == 0.98
    assert args["max_grad_norm"] == 0.3
    assert args["draft_vocab_size"] == 32000
    assert args["loss_fn"] == "tv"
    assert args["num_layers"] == 2
    assert args["num_loops"] == (3 if algorithm == "leagle" else 1)
    assert args["draft_attn_impl"] == "sdpa"


@pytest.mark.parametrize("algorithm", ["eagle3", "leagle"])
def test_resume_uses_saved_recipe_and_can_disable_best_only(algorithm, tmp_path):
    original = TrainConfig.resolve(
        launch_args(
            algorithm,
            MODEL="model",
            NUM_LAYERS="2",
            NUM_LOOPS="3",
            LR="0.00003",
            ADAM_BETA1="0.85",
            ADAM_BETA2="0.98",
            MAX_GRAD_NORM="0.3",
            DRAFT_VOCAB_SIZE="32000",
        )
    )
    path = tmp_path / "checkpoints"
    path.mkdir()
    (path / "run.yaml").write_text(original.dump_yaml())
    flags = launch_args(algorithm, RESUME="1", OUTPUT_DIR=tmp_path.as_posix())
    args = TrainConfig.resolve(flags).flatten()
    assert not args["no_resume_from_checkpoint"]
    assert not args["save_best"]
    assert args["lr"] == 0.00003  # Original recipe, not the script's default.
    assert args["adam_beta1"] == 0.85
    assert args["adam_beta2"] == 0.98
    assert args["max_grad_norm"] == 0.3
    assert args["draft_vocab_size"] == 32000  # Resuming does not resize the head.
    assert args["num_layers"] == 2
    assert args["num_loops"] == (3 if algorithm == "leagle" else 1)


@pytest.mark.parametrize("algorithm", ["eagle3", "leagle"])
def test_resume_old_muon_yaml_keeps_historical_optimizer_and_clipping(
    algorithm, tmp_path
):
    path = tmp_path / "checkpoints"
    path.mkdir()
    (path / "run.yaml").write_text(
        f"train:\n  speculator_type: {algorithm}\n  training_recipe: upstream\n"
        "  verifier:\n    verifier_name_or_path: model\n"
        "  draft:\n    draft_attn_impl: sdpa\n"
        "  optimizer:\n    optimizer: muon\n    lr: 0.0001\n    muon_lr: 0.0001\n"
        "  loss:\n    loss_fn: kl_div\n    loss_implementation: eager\n"
    )
    args = TrainConfig.resolve(
        launch_args(algorithm, RESUME="1", OUTPUT_DIR=tmp_path.as_posix())
    ).flatten()
    assert args["optimizer"] == "muon"
    assert args["lr"] == args["muon_lr"] == 1e-4
    assert args["adam_beta1"] == 0.9
    assert args["adam_beta2"] == 0.999
    assert args["max_grad_norm"] == 1.0
    assert args["loss_fn"] == "kl_div"
    assert args["loss_implementation"] == "eager"


def test_memory_flags_can_be_disabled():
    args = TrainConfig.resolve(
        launch_args(
            "leagle", MODEL="model", FSDP_SHARD="0", ACTIVATION_CHECKPOINTING="0"
        )
    ).flatten()
    assert not args["fsdp_shard"]
    assert not args["activation_checkpointing"]


def test_priority_switches_keep_delete_policy_and_resume_overrides(tmp_path):
    flags = (
        "LEAGLE_TEACHER_CACHE",
        "LEAGLE_TEACHER_CACHE_SUPERVISED",
        "LEAGLE_CACHE_FROZEN_HEAD_WEIGHTS",
        "LEAGLE_CACHE_TEACHER_INDICES",
        "LEAGLE_SHARED_LOSS_NORMALIZATION",
        "LEAGLE_STREAM_MAIN_LOSS",
        "LEAGLE_SHARE_OUTPUT_HEAD",
        "LEAGLE_FSDP_KEEP_FORWARD_PARAMS",
    )
    config = TrainConfig.resolve(
        launch_args(
            "leagle", MODEL="model", FSDP_SHARD="1", **dict.fromkeys(flags, "1")
        )
    )
    assert all(config.flatten()[name.lower()] for name in flags)
    assert config.flatten()["on_generate"] == "delete"
    path = tmp_path / "checkpoints"
    path.mkdir()
    (path / "run.yaml").write_text(config.dump_yaml())
    for overrides, enabled in (
        ({}, True),
        (
            {"LEAGLE_SAFE_OPTIMIZATIONS": "0", "LEAGLE_NUMERICAL_OPTIMIZATIONS": "0"},
            False,
        ),
    ):
        resumed = TrainConfig.resolve(
            launch_args(
                "leagle", RESUME="1", OUTPUT_DIR=tmp_path.as_posix(), **overrides
            )
        ).flatten()
        assert all(resumed[name.lower()] is enabled for name in flags)
        assert resumed["on_generate"] == "delete"


def test_leagle_log_frequency_can_be_overridden_on_new_and_resumed_runs(tmp_path):
    original = TrainConfig.resolve(launch_args("leagle", MODEL="model", LOG_FREQ="3"))
    assert original.flatten()["log_freq"] == 3
    path = tmp_path / "checkpoints"
    path.mkdir()
    (path / "run.yaml").write_text(original.dump_yaml())
    resumed = TrainConfig.resolve(
        launch_args("leagle", RESUME="1", OUTPUT_DIR=tmp_path.as_posix(), LOG_FREQ="1")
    )
    assert resumed.flatten()["log_freq"] == 1


def test_leagle_profile_frequency_can_be_overridden_on_new_and_resumed_runs(tmp_path):
    defaults = TrainConfig.resolve(launch_args("leagle", MODEL="model"))
    assert defaults.flatten()["profile_freq"] == 0
    original = TrainConfig.resolve(
        launch_args("leagle", MODEL="model", PROFILE_FREQ="10")
    )
    assert original.flatten()["profile_freq"] == 10
    path = tmp_path / "checkpoints"
    path.mkdir()
    (path / "run.yaml").write_text(original.dump_yaml())
    for overrides, expected in (
        ({}, 10),
        ({"PROFILE_FREQ": "0"}, 0),
        ({"PROFILE_FREQ": "5"}, 5),
    ):
        resumed = TrainConfig.resolve(
            launch_args(
                "leagle", RESUME="1", OUTPUT_DIR=tmp_path.as_posix(), **overrides
            )
        )
        assert resumed.flatten()["profile_freq"] == expected


@pytest.mark.parametrize("algorithm", ["eagle3", "leagle"])
def test_script_uses_checkout_with_selected_python(algorithm):
    command = launch_command(
        algorithm, PYTHON="/selected env/bin/python", PYTHONPATH="/old-installed-code"
    )
    python_index = command.index("/selected env/bin/python")
    assert command[python_index + 1 : python_index + 3] == [
        "-m",
        "torch.distributed.run",
    ]
    path = next(
        arg.removeprefix("PYTHONPATH=")
        for arg in command[:python_index]
        if arg.startswith("PYTHONPATH=")
    )
    # Bash emits POSIX paths on Windows too. The repo must precede inherited code.
    repo_path = subprocess.check_output(  # noqa: S603 -- Only resolves the test cwd.
        [BASH, "-c", "pwd"], cwd=ROOT, text=True
    ).strip()
    assert path.split(":")[:3] == [
        f"{repo_path}/src",
        f"{repo_path}/hs_connectors/src",
        repo_path,
    ]
    assert path.endswith(":/old-installed-code")


@pytest.mark.parametrize("algorithm", ["eagle3", "leagle"])
def test_actual_module_entrypoint_accepts_script_flags(
    algorithm, monkeypatch, capsys, tmp_path
):
    flags = launch_args(algorithm, MODEL="model")
    monkeypatch.setattr("sys.argv", ["speculators.train", *flags, "--dump-config"])
    with pytest.raises(SystemExit) as result:
        runpy.run_module("speculators.train", run_name="__main__")
    output = capsys.readouterr()
    assert result.value.code == 0, output.err
    path = tmp_path / "run.yaml"
    path.write_text(output.out)
    config = TrainConfig.resolve(["--config", str(path)]).flatten()
    assert config["draft_vocab_size"] == 151936
    assert config["adam_beta1"] == 0.9
    assert config["adam_beta2"] == (0.95 if algorithm == "eagle3" else 0.999)
    assert config["max_grad_norm"] == (0.5 if algorithm == "eagle3" else 1.0)
