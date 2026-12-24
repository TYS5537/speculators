"""Token AR to block AR initialization and checkpoint policy."""

import json

import pytest
import torch
from safetensors.torch import load_file

from speculators.train import cli
from speculators.train.config import TrainConfig
from speculators.train.legacy_cli import parse_train_args
from tests.unit.evaluate.test_leagle_offline_eval import make_real_models
from tests.unit.train.config.test_eagle_train_scripts import launch_args

_BASE = ["--verifier-name-or-path", "model", "--speculator-type", "leagle"]


@pytest.mark.parametrize("parse", [parse_train_args, TrainConfig.resolve])
def test_block_size_rejects_invalid_values(parse):
    for size in ("0", "-1", "8"):
        with pytest.raises(SystemExit):
            parse([*_BASE, "--ttt-steps", "7", "--leagle-block-size", size])
    with pytest.raises(SystemExit):
        parse([*_BASE[:-1], "dspark", "--leagle-block-size", "3"])


def test_launch_block_width_is_independent_of_ttt_and_reloads(tmp_path):
    args = launch_args("leagle", MODEL="model", LEAGLE_BLOCK_SIZE="3", TTT_STEPS="7")
    cfg = TrainConfig.resolve(args)
    assert (
        cfg.draft.leagle_block_size
        == parse_train_args([*_BASE, "--leagle-block-size", "3"]).leagle_block_size
        == 3
    )
    assert cfg.loss.ttt_steps == 7
    path = tmp_path / "checkpoints"
    path.mkdir()
    (path / "run.yaml").write_text(cfg.dump_yaml())
    resume = launch_args("leagle", RESUME="1", OUTPUT_DIR=tmp_path.as_posix())
    assert TrainConfig.resolve(resume).draft.leagle_block_size == 3


def test_fresh_draft_keeps_token_horizon_separate_from_block_width(tmp_path):
    target, _ = make_real_models(reduced=False)
    verifier, stage = tmp_path / "target", tmp_path / "stage"
    target.save_pretrained(verifier)
    cfg = TrainConfig.resolve(
        [
            "--verifier-name-or-path",
            str(verifier),
            "--speculator-type",
            "leagle",
            "--mask-token-id",
            "0",
            "--target-layer-ids",
            "1",
            "2",
            "--leagle-block-size",
            "3",
            "--ttt-steps",
            "7",
            "--save-path",
            str(stage),
            "--dry-run",
        ]
    )
    cli.main(cfg)
    config = json.loads((stage / "config.json").read_text(encoding="utf-8"))
    rank = target.config.hidden_size // 8
    assert config["candidate_head"]
    assert not config["candidate_rerank"]
    assert config["candidate_head_rank"] == rank
    restored = TrainConfig.resolve(["--config", str(stage / "run.yaml")])
    assert restored.draft.candidate_head_rank == rank
    assert config["leagle_block_size"] == 3
    assert (
        config["speculators_config"]["proposal_methods"][0]["speculative_tokens"] == 7
    )
    assert "block_head.up.weight" in load_file(stage / "model.safetensors")


def test_ar_conversion_inherits_weights_and_roundtrips_from_block_checkpoint(tmp_path):
    target, draft = make_real_models(reduced=True)
    verifier, source, stage, output = (
        tmp_path / name for name in ("verifier", "ar", "blocks", "finetune")
    )
    target.save_pretrained(verifier)
    draft.bfloat16().save_pretrained(source)
    # Existing token AR checkpoints predate the block field.
    path = source / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config.pop("leagle_block_size", None)
    path.write_text(json.dumps(config), encoding="utf-8")

    def initialize(origin, destination, *flags):
        args = [
            "--verifier-name-or-path",
            str(verifier),
            "--speculator-type",
            "leagle",
            "--from-pretrained",
            str(origin),
            "--save-path",
            str(destination),
            "--no-resume-from-checkpoint",
            "--dry-run",
            *flags,
        ]
        cli.main(TrainConfig.resolve(args))
        return load_file(destination / "model.safetensors")

    block = initialize(source, stage, "--leagle-block-size", "3")
    for name, value in load_file(source / "model.safetensors").items():
        torch.testing.assert_close(block[name], value, atol=0, rtol=0)
    assert any(name.startswith("block_head.") for name in block)
    assert json.loads(path.read_text(encoding="utf-8")) == config
    for extra in (
        ["--leagle-block-size", "2"],
        ["--leagle-block-size", "1"],
        ["--ttt-steps", "2"],
    ):
        with pytest.raises(ValueError, match="leagle-block-size"):
            initialize(stage, output, *extra)
    restored = initialize(stage, output)
    torch.testing.assert_close(block, restored, atol=0, rtol=0)
    manifest = TrainConfig.resolve(["--config", str(output / "run.yaml")])
    assert manifest.draft.leagle_block_size == 3
    assert manifest.loss.ttt_steps == 7
