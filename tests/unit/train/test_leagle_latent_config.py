"""LEAGLE's rollout conditioning must agree across flags, manifests and weights."""

import json

import pytest
import torch

from speculators import SpeculatorModelConfig
from speculators.train import cli
from speculators.train.config import TrainConfig
from speculators.train.legacy_cli import parse_train_args
from speculators.train.model_config import plan_pretrained_config_overrides
from speculators.train.model_init import build_draft_model
from tests.unit.models.test_leagle import make_model

_BASE = ["--verifier-name-or-path", "local", "--speculator-type", "leagle"]


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], False),
        (["--leagle-latent-rollout"], True),
        (["--no-leagle-latent-rollout"], False),
    ],
)
def test_rollout_flags_in_both_cli_and_yaml(tmp_path, flags, expected):
    args = parse_train_args([*_BASE, *flags])
    cfg = TrainConfig.resolve([*_BASE, *flags])
    assert cfg.draft.leagle_latent_rollout is args.leagle_latent_rollout is expected
    yaml = tmp_path / "run.yaml"
    yaml.write_text(cfg.dump_yaml(), encoding="utf-8")
    assert (
        TrainConfig.resolve(["--config", str(yaml)]).draft.leagle_latent_rollout
        is expected
    )
    if flags:
        assert "leagle_latent_rollout" in args._provided_model_config_dests
    else:
        assert "leagle_latent_rollout" not in args._provided_model_config_dests


def test_pretrained_rollout_uses_saved_model_field_in_both_cli(tmp_path):
    source = make_model().config
    source.latent_rollout = True
    source.save_pretrained(tmp_path)
    flags = ["--verifier-name-or-path", "local", "--from-pretrained", str(tmp_path)]
    args = parse_train_args(flags)
    loaded = SpeculatorModelConfig.from_pretrained(tmp_path, local_files_only=True)
    inherited, overrides = plan_pretrained_config_overrides(args, loaded, set())
    assert inherited["leagle_latent_rollout"] is True
    assert not overrides
    cfg = TrainConfig.resolve(flags)
    cli._resolve_checkpoint_rollout(cfg, loaded)
    assert cfg.draft.leagle_latent_rollout
    assert cfg.provenance["leagle_latent_rollout"] == "checkpoint"
    explicit = parse_train_args([*flags, "--no-leagle-latent-rollout"])
    with pytest.raises(ValueError, match="--leagle-latent-rollout=False"):
        plan_pretrained_config_overrides(
            explicit, loaded, explicit._provided_model_config_dests
        )
    with pytest.raises(ValueError, match="--leagle-latent-rollout=False"):
        cli._resolve_checkpoint_rollout(
            TrainConfig.resolve([*flags, "--no-leagle-latent-rollout"]), loaded
        )

    config_path = tmp_path / "config.json"
    historical = json.loads(config_path.read_text(encoding="utf-8"))
    historical.pop("latent_rollout")
    config_path.write_text(json.dumps(historical), encoding="utf-8")
    assert (
        SpeculatorModelConfig.from_pretrained(
            tmp_path, local_files_only=True
        ).latent_rollout
        is False
    )


def test_auto_resume_inherits_latent_or_historical_mode_before_saving_yaml(tmp_path):
    checkpoint = tmp_path / "0"
    checkpoint.mkdir()
    flags = [*_BASE, "--save-path", str(tmp_path)]
    config_path = checkpoint / "config.json"
    config_path.write_text('{"latent_rollout": true}', encoding="utf-8")
    inherited = TrainConfig.resolve(flags)
    cli._resolve_checkpoint_rollout(inherited)
    assert inherited.draft.leagle_latent_rollout
    assert "leagle_latent_rollout: true" in inherited.dump_yaml()
    with pytest.raises(ValueError, match="Cannot resume .*latent_rollout=False"):
        cli.main(TrainConfig.resolve([*flags, "--no-leagle-latent-rollout"]))
    config_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot resume .*latent_rollout=True"):
        cli.main(TrainConfig.resolve([*flags, "--leagle-latent-rollout"]))
    assert not (tmp_path / "run.yaml").exists()


@pytest.mark.parametrize("override", [[], ["--ttt-steps", "5"]])
def test_pretrained_latent_horizon_replays_from_manifest(tmp_path, override):
    source = make_model().config
    source.latent_rollout = True
    source.speculators_config.proposal_methods[0].speculative_tokens = 9
    source.save_pretrained(tmp_path)
    cfg = TrainConfig.resolve(
        [
            "--verifier-name-or-path",
            "local",
            "--from-pretrained",
            str(tmp_path),
            *override,
        ]
    )
    cfg = cli._resolve_checkpoint_recipe(cfg, source)
    cli._resolve_checkpoint_rollout(cfg, source)
    expected = 5 if override else 9
    assert cfg.speculator_type == "leagle"
    assert cfg.loss.ttt_steps == expected
    assert source.speculators_config.proposal_methods[0].speculative_tokens == expected
    manifest = tmp_path / "run.yaml"
    manifest.write_text(cfg.dump_yaml(), encoding="utf-8")
    replay = cli._resolve_checkpoint_recipe(
        TrainConfig.resolve(["--config", str(manifest)])
    )
    assert replay.loss.ttt_steps == expected
    assert replay.draft.leagle_latent_rollout


@pytest.mark.parametrize("parse", [parse_train_args, TrainConfig.resolve])
def test_fresh_latent_rollout_requires_leagle(parse):
    with pytest.raises(SystemExit):
        parse(["--verifier-name-or-path", "local", "--leagle-latent-rollout"])


@pytest.mark.parametrize("mode", ["state_projection", "distilled"])
def test_feedback_training_flags_and_source_conversion(tmp_path, mode):
    flags = [
        *_BASE,
        "--from-pretrained",
        "ar-source",
        "--leagle-latent-feedback",
        mode,
        "--leagle-feedback-rank",
        "8",
        "--leagle-feedback-top-k",
        "3",
        "--leagle-feedback-loss-weight",
        "0.25",
    ]
    cfg = TrainConfig.resolve(flags)
    args = parse_train_args(flags)
    assert args.leagle_latent_rollout
    assert cfg.draft.leagle_latent_rollout
    assert cfg.loss.leagle_feedback_top_k == args.leagle_feedback_top_k == 3
    assert (
        cfg.loss.leagle_feedback_loss_weight == args.leagle_feedback_loss_weight == 0.25
    )
    source = make_model().config
    inherited, overrides = plan_pretrained_config_overrides(
        args, source, args._provided_model_config_dests
    )
    assert overrides == {
        "latent_feedback": mode,
        "latent_rollout": True,
        "feedback_rank": 8,
    }
    assert inherited["leagle_latent_rollout"]
    cli._resolve_checkpoint_rollout(cfg, source)
    assert source.latent_rollout is False
    manifest = tmp_path / "run.yaml"
    manifest.write_text(cfg.dump_yaml())
    replay = TrainConfig.resolve(["--config", str(manifest)])
    assert replay.draft == cfg.draft
    assert replay.loss == cfg.loss


def test_feedback_auto_resume_inherits_or_rejects_destination(tmp_path):
    checkpoint = tmp_path / "0"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        '{"latent_rollout": true, "latent_feedback": "distilled", "feedback_rank": 12}'
    )
    flags = [*_BASE, "--save-path", str(tmp_path)]
    cfg = TrainConfig.resolve(flags)
    cli._resolve_checkpoint_rollout(cfg)
    assert cfg.draft.leagle_latent_feedback == "distilled"
    assert cfg.draft.leagle_feedback_rank == 12
    for flag, value in (
        ("--leagle-latent-feedback", "identity"),
        ("--leagle-feedback-rank", "8"),
    ):
        with pytest.raises(ValueError, match="Cannot resume"):
            cli._resolve_checkpoint_rollout(TrainConfig.resolve([*flags, flag, value]))


def test_converted_run_yaml_resumes_against_destination_and_original_ar_source(
    tmp_path,
):
    checkpoint = tmp_path / "0"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        '{"latent_rollout": true, "latent_feedback": "distilled", "feedback_rank": 8}'
    )
    source = make_model().config
    cfg = TrainConfig.resolve(
        [
            *_BASE,
            "--from-pretrained",
            "ar-source",
            "--no-resume-from-checkpoint",
            "--save-path",
            str(tmp_path),
            "--leagle-latent-feedback",
            "distilled",
            "--leagle-feedback-rank",
            "8",
            "--leagle-feedback-top-k",
            "3",
        ]
    )
    cli._resolve_checkpoint_rollout(cfg, source)
    manifest = tmp_path / "run.yaml"
    manifest.write_text(cfg.dump_yaml())
    flags = ["--config", str(manifest), "--resume-from-checkpoint"]
    resumed = TrainConfig.resolve(flags)
    cli._resolve_checkpoint_rollout(resumed, source)
    assert resumed.draft.leagle_latent_feedback == "distilled"
    assert resumed.draft.leagle_feedback_rank == 8
    assert resumed.loss.leagle_feedback_top_k == 3
    assert not source.latent_rollout
    with pytest.raises(ValueError, match="Cannot resume .*feedback_rank=4"):
        cli._resolve_checkpoint_rollout(
            TrainConfig.resolve([*flags, "--leagle-feedback-rank", "4"]), source
        )


@pytest.mark.parametrize("source_mode", ["identity", "state_projection"])
def test_weighted_checkpoint_converts_after_loading_original_weights(
    tmp_path, monkeypatch, source_mode
):
    original = make_model()
    if source_mode == "state_projection":
        original.configure_latent_feedback("state_projection", 4)
    original.save_pretrained(tmp_path)
    model_type = type(original)
    # Source draft weights are real; avoid resolving an external target model.
    monkeypatch.setattr(model_type, "load_verifier_weights", lambda self: None)
    args = parse_train_args(
        [
            *_BASE,
            "--from-pretrained",
            str(tmp_path),
            "--leagle-latent-feedback",
            "distilled",
            "--leagle-feedback-rank",
            "4",
            "--draft-attn-impl",
            "eager",
        ]
    )
    converted = build_draft_model(args, model_type, None, None, None)
    assert converted.config.latent_feedback == "distilled"
    assert converted.config.feedback_rank == 4
    assert converted.feedback_mlp is not None
    torch.testing.assert_close(converted.input_fc.weight, original.input_fc.weight)
    saved_source = SpeculatorModelConfig.from_pretrained(tmp_path)
    assert saved_source.latent_feedback == source_mode


@pytest.mark.parametrize("parse", [parse_train_args, TrainConfig.resolve])
def test_explicit_ar_and_feedback_conflict(parse):
    with pytest.raises(SystemExit):
        parse(
            [
                *_BASE,
                "--leagle-latent-feedback",
                "distilled",
                "--no-leagle-latent-rollout",
            ]
        )
