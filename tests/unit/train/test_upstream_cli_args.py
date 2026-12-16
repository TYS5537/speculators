"""Tests for CLI arguments."""

import argparse

import pytest

from speculators import losses
from speculators.losses import eager
from speculators.models.dspark.core import DSparkDraftModel
from speculators.models.leagle.core import LEagleDraftModel
from speculators.train.config import TrainConfig


def _parse(monkeypatch, extra: list[str]) -> argparse.Namespace:
    cfg = TrainConfig.resolve(["--verifier-name-or-path", "dummy", *extra])
    return argparse.Namespace(**cfg.flatten())


def test_leagle_default_uses_kl(monkeypatch):
    args = _parse(monkeypatch, [])
    train_kw, val_kw = LEagleDraftModel.get_trainer_kwargs(**vars(args))
    assert "kl_div" in train_kw["loss_config"]
    assert train_kw["loss_config"]["kl_div"][0] is losses.kl_div_loss
    assert "kl_div" in val_kw["loss_config"]


def test_leagle_explicit_ce(monkeypatch):
    args = _parse(monkeypatch, ["--loss-fn", "ce"])
    train_kw, val_kw = LEagleDraftModel.get_trainer_kwargs(**vars(args))
    assert "ce" in train_kw["loss_config"]
    assert train_kw["loss_config"]["ce"][0] is losses.ce_loss
    assert "ce" in val_kw["loss_config"]


def test_dspark_default_uses_kl(monkeypatch):
    args = _parse(monkeypatch, [])
    train_kw, val_kw = DSparkDraftModel.get_trainer_kwargs(**vars(args))
    assert "kl_div" in train_kw["loss_config"]
    assert train_kw["loss_config"]["kl_div"][0] is losses.kl_div_loss
    assert train_kw["tv_loss_fn"] is losses.tv_loss
    assert "kl_div" in val_kw["loss_config"]
    assert train_kw["confidence_head_alpha"] == 1.0
    assert val_kw["confidence_head_alpha"] == 1.0


def test_dspark_explicit_eager(monkeypatch):
    args = _parse(monkeypatch, ["--loss-implementation", "eager"])
    train_kw, val_kw = DSparkDraftModel.get_trainer_kwargs(**vars(args))
    assert train_kw["loss_config"]["kl_div"][0] is eager.kl_div_loss
    assert train_kw["tv_loss_fn"] is eager.tv_loss
    assert val_kw["tv_loss_fn"] is eager.tv_loss


def test_dspark_compound_loss(monkeypatch):
    args = _parse(monkeypatch, ["--loss-fn", '{"ce": 0.1, "tv": 0.9}'])
    train_kw, val_kw = DSparkDraftModel.get_trainer_kwargs(**vars(args))
    assert "ce" in train_kw["loss_config"]
    assert train_kw["loss_config"]["ce"][0] is losses.ce_loss
    assert train_kw["loss_config"]["ce"][1] == 0.1
    assert "tv" in train_kw["loss_config"]
    assert train_kw["loss_config"]["tv"][0] is losses.tv_loss
    assert train_kw["loss_config"]["tv"][1] == 0.9
    assert "ce" in val_kw["loss_config"]
    assert "tv" in val_kw["loss_config"]


def test_dspark_confidence_head_alpha(monkeypatch):
    args = _parse(monkeypatch, ["--confidence-head-alpha", "0.5"])
    train_kw, val_kw = DSparkDraftModel.get_trainer_kwargs(**vars(args))
    assert train_kw["confidence_head_alpha"] == 0.5
    assert val_kw["confidence_head_alpha"] == 0.5


def test_dspark_defaults_block_size_to_8(monkeypatch):
    # block_size is shared with dspark, which never had block_size=16 validated.
    args = _parse(monkeypatch, ["--speculator-type", "dspark"])
    assert args.block_size == 8


def test_no_norm_before_fc_flag(monkeypatch):
    args = _parse(monkeypatch, ["--no-norm-before-fc"])
    assert args.norm_before_fc is False


def test_no_norm_output_flag(monkeypatch):
    args = _parse(monkeypatch, ["--no-norm-output"])
    assert args.norm_output is False


# ---------------------------------------------------------------------------
# --max-steps
# ---------------------------------------------------------------------------


def test_max_steps_default_is_none(monkeypatch):
    args = _parse(monkeypatch, [])
    assert args.max_steps is None


def test_max_steps_explicit(monkeypatch):
    args = _parse(monkeypatch, ["--max-steps", "15"])
    assert args.max_steps == 15


def test_max_steps_rejects_non_positive(monkeypatch):
    with pytest.raises(SystemExit):
        _parse(monkeypatch, ["--max-steps", "0"])
