"""Both training entry points preserve full-position LEAGLE unless configured."""

from types import SimpleNamespace

import pytest

from speculators.models.leagle import LEagleDraftModel
from speculators.train.cli import _resolve_checkpoint_recipe
from speculators.train.config import TrainConfig
from speculators.train.legacy_cli import parse_train_args

BASE = ["--verifier-name-or-path", "target"]


@pytest.mark.parametrize("budget", [None, 0, 7])
def test_leagle_anchor_defaults_and_explicit_override(budget):
    flags = [*BASE, "--speculator-type", "leagle"]
    if budget is not None:
        flags.extend(["--max-anchors", str(budget)])
    expected = budget or 0
    assert parse_train_args(flags).max_anchors == expected
    for recipe in ("upstream", "legacy"):
        cfg = TrainConfig.resolve([*flags, "--training-recipe", recipe])
        assert cfg.data.max_anchors == expected
        train, val = LEagleDraftModel.get_trainer_kwargs(**cfg.flatten())
        assert train["max_anchors"] == val["max_anchors"] == expected


@pytest.mark.parametrize(
    ("flags", "expected"), [([], 0), (["--max-anchors", "512"], 512)]
)
def test_checkpoint_inferred_leagle_preserves_explicit_budget(flags, expected):
    cfg = TrainConfig.resolve([*BASE, "--from-pretrained", "draft", *flags])
    saved = SimpleNamespace(speculators_model_type="leagle")
    assert _resolve_checkpoint_recipe(cfg, saved).data.max_anchors == expected


def test_from_flat_manifest_keeps_explicit_leagle_budget(tmp_path):
    cfg = TrainConfig.from_flat(
        {
            "speculator_type": "leagle",
            "verifier_name_or_path": "target",
            "max_anchors": 512,
        }
    )
    path = tmp_path / "run.yaml"
    path.write_text(cfg.dump_yaml())
    assert TrainConfig.resolve(["--config", str(path)]).data.max_anchors == 512


@pytest.mark.parametrize("parser", [TrainConfig.resolve, parse_train_args])
def test_negative_anchor_budget_is_rejected(parser):
    with pytest.raises(SystemExit):
        parser([*BASE, "--speculator-type", "leagle", "--max-anchors", "-1"])
