"""LEAGLE's rollout conditioning must agree across flags, manifests and weights."""

import json

import pytest

from speculators import SpeculatorModelConfig
from speculators.train import cli
from speculators.train.config import TrainConfig
from speculators.train.legacy_cli import parse_train_args
from speculators.train.model_config import plan_pretrained_config_overrides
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
