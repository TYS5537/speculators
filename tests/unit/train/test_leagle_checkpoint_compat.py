"""LEAGLE checkpoint compatibility, finetuning and resume."""

import argparse
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from speculators import SpeculatorModelConfig
from speculators.models.leagle import LEagleDraftModel
from speculators.train import cli
from speculators.train.config import TrainConfig
from speculators.train.legacy_cli import parse_train_args
from speculators.train.model_init import build_draft_model
from tests.unit.evaluate.test_leagle_offline_eval import make_real_models
from tests.unit.models.test_leagle import make_model

_BASE = ["--verifier-name-or-path", "local", "--speculator-type", "leagle"]


def test_finetune_without_explicit_steps_inherits_source_horizon(tmp_path):
    _, original = make_real_models()
    original.config.speculators_config.proposal_methods[0].speculative_tokens = 9
    cfg = TrainConfig.resolve(
        [*_BASE, "--from-pretrained", "draft", "--no-resume-from-checkpoint"]
    )
    cli._resolve_checkpoint_recipe(cfg, original.config)
    assert cfg.loss.ttt_steps == 9
    manifest = tmp_path / "run.yaml"
    manifest.write_text(cfg.dump_yaml())
    restored = TrainConfig.resolve(
        ["--config", str(manifest), "--resume-from-checkpoint"]
    )
    assert restored.loss.ttt_steps == 9


def test_changing_ttt_requires_fresh_state_and_resume_uses_current_stage(tmp_path):
    _, draft = make_real_models()
    source, output = tmp_path / "source", tmp_path / "stage"
    draft.save_pretrained(source)
    flags = [*_BASE, "--from-pretrained", str(source), "--save-path", str(output)]
    with pytest.raises(ValueError, match="requires --no-resume-from-checkpoint"):
        cli._resolve_checkpoint_recipe(
            TrainConfig.resolve([*flags, "--ttt-steps", "15"])
        )

    stage = TrainConfig.resolve(
        [*flags, "--ttt-steps", "15", "--no-resume-from-checkpoint"]
    )
    # Simulate an older second-stage export that retained the initializer's 7.
    draft.config.save_pretrained(output / "0")
    manifest = output / "run.yaml"
    manifest.write_text(stage.dump_yaml())
    resume = ["--config", str(manifest), "--resume-from-checkpoint"]
    assert (
        cli._resolve_checkpoint_recipe(TrainConfig.resolve(resume)).loss.ttt_steps == 15
    )
    with pytest.raises(ValueError, match="from 15 to 7"):
        cli._resolve_checkpoint_recipe(
            TrainConfig.resolve([*resume, "--ttt-steps", "7"])
        )


def test_finetune_cli_uses_checkpoint_vocab_and_separate_output(tmp_path):
    target, draft = make_real_models(reduced=True)
    target_path, source, output = (
        tmp_path / name for name in ("target", "source", "new")
    )
    target.save_pretrained(target_path)
    draft.save_pretrained(source)
    data = tmp_path / "data"
    data.mkdir()
    for key in ("t2d", "d2t"):
        (data / f"{key}.npy").write_bytes(b"unrelated dataset cache")
    argv = [
        "--speculator-type",
        "leagle",
        "--from-pretrained",
        str(source),
        "--verifier-name-or-path",
        str(target_path),
        "--draft-attn-impl",
        "sdpa",
        "--training-recipe",
        "legacy",
        "--data-path",
        str(data),
        "--ttt-steps",
        "15",
        "--no-resume-from-checkpoint",
        "--dry-run",
    ]
    with pytest.raises(ValueError, match="separate save directory"):
        cli.main(TrainConfig.resolve([*argv, "--save-path", str(source)]))
    assert not (source / "run.yaml").exists()
    cfg = TrainConfig.resolve([*argv, "--save-path", str(output)])
    with pytest.raises(ValueError, match="requires a LEAGLE checkpoint"):
        cli._resolve_checkpoint_recipe(
            cfg, SimpleNamespace(speculators_model_type="dspark")
        )
    cli.main(cfg)
    weights = load_file(output / "model.safetensors")
    for key in ("t2d", "d2t"):
        torch.testing.assert_close(weights[key], draft.state_dict()[key])
    restored = TrainConfig.resolve(
        ["--config", str(output / "run.yaml"), "--resume-from-checkpoint"]
    )
    assert restored.loss.ttt_steps == 15


@pytest.mark.parametrize("reduced", [False, True])
def test_finetune_saved_bf16_backbone_and_export_rollout(tmp_path, reduced):
    target, original = make_real_models(
        loops=2, reduced=reduced, candidate_head=not reduced
    )
    target_path, source = tmp_path / "target", tmp_path / "source"
    target.bfloat16().save_pretrained(target_path)
    original.bfloat16().save_pretrained(source)
    cfg = TrainConfig.resolve(
        [
            "--verifier-name-or-path",
            str(target_path),
            "--speculator-type",
            "leagle",
            "--from-pretrained",
            str(source),
            "--no-resume-from-checkpoint",
            "--ttt-steps",
            "15",
            "--draft-attn-impl",
            "sdpa",
            "--loss-implementation",
            "legacy",
            "--loss-fn",
            '{"ce":0.1,"tv":0.9}',
        ]
    )
    cfg = cli._resolve_checkpoint_recipe(cfg)
    args = argparse.Namespace(**cfg.flatten())
    args._provided_model_config_dests = {
        key for key, origin in cfg.provenance.items() if origin != "default"
    }
    model = build_draft_model(args, LEagleDraftModel, None, None, None)
    assert model.config.num_loops == 2
    assert model.config.speculators_config.verifier.name_or_path == str(target_path)
    for name, saved in original.state_dict().items():
        expected = saved.float() if saved.is_floating_point() else saved
        torch.testing.assert_close(model.state_dict()[name], expected, atol=0, rtol=0)

    train, validation = model.get_trainer_kwargs(**vars(args))
    assert train["ttt_steps"] == validation["ttt_steps"] == 15
    assert not model.candidate_head_only
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = {
        "hidden_states": torch.randn(1, 18, 32, dtype=torch.bfloat16),
        "verifier_last_hidden_states": torch.randn(1, 18, 16, dtype=torch.bfloat16),
        "input_ids": torch.arange(18).unsqueeze(0),
        "document_ids": torch.zeros(1, 18, dtype=torch.long),
        "loss_mask": torch.ones(1, 18),
        "position_ids": torch.arange(1, 19).unsqueeze(0),
    }
    before = model.input_fc.weight.detach().clone()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, loss, _ = model(**batch, **train)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(model.input_fc.weight.grad).all()
    assert not optimizer.state
    optimizer.step()
    assert not torch.equal(before, model.input_fc.weight)
    state = optimizer.state[model.input_fc.weight]
    assert state["exp_avg"].dtype == state["exp_avg_sq"].dtype == torch.float32

    output = tmp_path / "finetuned"
    model.save_pretrained(output)
    assert (
        SpeculatorModelConfig.from_pretrained(output)
        .speculators_config.proposal_methods[0]
        .speculative_tokens
        == 15
    )
    assert (
        SpeculatorModelConfig.from_pretrained(source)
        .speculators_config.proposal_methods[0]
        .speculative_tokens
        == 7
    )


@pytest.mark.parametrize("parse", [parse_train_args, TrainConfig.resolve])
@pytest.mark.parametrize(
    "flag", ["--leagle-latent-rollout", "--no-leagle-latent-rollout"]
)
def test_removed_rollout_flags_are_rejected(parse, flag):
    with pytest.raises(SystemExit):
        parse([*_BASE, flag])


@pytest.mark.parametrize(
    "legacy_fields",
    [{}, {"latent_rollout": False, "latent_feedback": "identity", "feedback_rank": 64}],
)
def test_ar_checkpoint_loads_and_discards_inactive_fields(tmp_path, legacy_fields):
    checkpoint = tmp_path / "0"
    make_model().config.save_pretrained(checkpoint)
    path = checkpoint / "config.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert "latent_rollout" not in saved
    path.write_text(json.dumps({**saved, **legacy_fields}), encoding="utf-8")

    loaded = SpeculatorModelConfig.from_pretrained(checkpoint, local_files_only=True)
    cfg = TrainConfig.resolve([*_BASE, "--save-path", str(tmp_path)])
    cli._resolve_checkpoint_rollout(cfg)
    loaded.save_pretrained(tmp_path / "roundtrip")
    written = json.loads(
        (tmp_path / "roundtrip/config.json").read_text(encoding="utf-8")
    )
    assert {"latent_rollout", "latent_feedback", "feedback_rank"}.isdisjoint(written)


@pytest.mark.parametrize(
    ("metadata", "error"),
    [
        ({"latent_rollout": True}, "Unsupported LEAGLE latent_rollout"),
        (
            {"latent_rollout": True, "latent_feedback": "state_projection"},
            "Unsupported LEAGLE latent_feedback",
        ),
        (
            {"latent_rollout": True, "latent_feedback": "distilled"},
            "Unsupported LEAGLE latent_feedback",
        ),
    ],
)
def test_retired_checkpoint_rejected_on_load_and_resume(tmp_path, metadata, error):
    checkpoint = tmp_path / "0"
    make_model().config.save_pretrained(checkpoint)
    path = checkpoint / "config.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**saved, **metadata}), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        SpeculatorModelConfig.from_pretrained(checkpoint, local_files_only=True)
    cfg = TrainConfig.resolve([*_BASE, "--save-path", str(tmp_path)])
    with pytest.raises(ValueError, match=error):
        cli._resolve_checkpoint_rollout(cfg)
