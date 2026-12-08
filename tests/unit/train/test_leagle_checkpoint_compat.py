"""Only token-conditioned LEAGLE checkpoints can be loaded and resumed."""

import json

import pytest

from speculators import SpeculatorModelConfig
from speculators.train import cli
from speculators.train.config import TrainConfig
from speculators.train.legacy_cli import parse_train_args
from tests.unit.models.test_leagle import make_model

_BASE = ["--verifier-name-or-path", "local", "--speculator-type", "leagle"]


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
