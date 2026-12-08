"""Tests for CLI arguments."""

import pytest

from scripts.train import parse_args
from speculators.models.dspark.core import DSparkDraftModel
from speculators.models.metrics import ce_loss, tv_loss_fused_or_eager


def _parse(monkeypatch, extra: list[str]):
    monkeypatch.setattr(
        "sys.argv", ["train.py", "--verifier-name-or-path", "dummy"] + extra
    )
    return parse_args()


def test_activation_checkpointing_defaults_off(monkeypatch):
    args = _parse(monkeypatch, [])
    assert args.activation_checkpointing is False


@pytest.mark.parametrize("fsdp", [False, True])
def test_activation_checkpointing_independent_of_fsdp(monkeypatch, fsdp):
    flags = ["--speculator-type", "dspark", "--activation-checkpointing"]
    if fsdp:
        flags.append("--fsdp-shard")
    args = _parse(monkeypatch, flags)
    assert args.activation_checkpointing is True
    assert args.fsdp_shard is fsdp
    train_kw, val_kw = DSparkDraftModel.get_trainer_kwargs(**vars(args))
    assert "activation_checkpointing" not in train_kw
    assert "activation_checkpointing" not in val_kw


# ---------------------------------------------------------------------------
# Ensure CLI args flow correctly through vars(args) into get_trainer_kwargs
# ---------------------------------------------------------------------------


def test_dspark_legacy_default_uses_paper_loss(monkeypatch):
    args = _parse(monkeypatch, [])
    train_kw, val_kw = DSparkDraftModel.get_trainer_kwargs(**vars(args))
    for kwargs in (train_kw, val_kw):
        assert set(kwargs["loss_config"]) == {"ce", "tv"}
        assert kwargs["loss_config"]["ce"][1] == 0.1
        assert kwargs["loss_config"]["tv"][1] == 0.9
        assert kwargs["gamma"] == 7.0


def test_dspark_explicit_ce(monkeypatch):
    args = _parse(monkeypatch, ["--loss-fn", "ce"])
    train_kw, val_kw = DSparkDraftModel.get_trainer_kwargs(**vars(args))
    assert "ce" in train_kw["loss_config"]
    assert train_kw["loss_config"]["ce"][0] is ce_loss
    assert "ce" in val_kw["loss_config"]
    assert train_kw["gamma"] == 7.0
    assert val_kw["gamma"] == 7.0


def test_dspark_explicit_decay_gamma(monkeypatch):
    args = _parse(monkeypatch, ["--dflash-decay-gamma", "7.0"])
    train_kw, val_kw = DSparkDraftModel.get_trainer_kwargs(**vars(args))
    assert train_kw["gamma"] == 7.0
    assert val_kw["gamma"] == 7.0


def test_dspark_decay_gamma_falls_back_when_omitted():
    train_kw, val_kw = DSparkDraftModel.get_trainer_kwargs(loss_fn="kl_div")
    assert train_kw["gamma"] == 7.0
    assert val_kw["gamma"] == 7.0


def test_dspark_explicit_recipe_overrides_win(monkeypatch):
    args = _parse(
        monkeypatch,
        [
            "--speculator-type",
            "dspark",
            "--block-size",
            "8",
            "--dflash-decay-gamma",
            "4",
            "--num-layers",
            "3",
            "--epochs",
            "2",
            "--loss-fn",
            "kl_div",
            "--confidence-loss-weighting",
            "uniform",
        ],
    )
    assert args.block_size == 8
    assert args.dflash_decay_gamma == 4.0
    assert args.num_layers == 3
    assert args.epochs == 2
    assert args.loss_fn == "kl_div"
    assert args.confidence_loss_weighting == "uniform"


def test_dspark_compound_loss(monkeypatch):
    args = _parse(monkeypatch, ["--loss-fn", '{"ce": 0.1, "tv": 0.9}'])
    train_kw, val_kw = DSparkDraftModel.get_trainer_kwargs(**vars(args))
    assert "ce" in train_kw["loss_config"]
    assert train_kw["loss_config"]["ce"][0] is ce_loss
    assert train_kw["loss_config"]["ce"][1] == 0.1
    assert "tv" in train_kw["loss_config"]
    assert train_kw["loss_config"]["tv"][0] is tv_loss_fused_or_eager
    assert train_kw["loss_config"]["tv"][1] == 0.9
    assert "ce" in val_kw["loss_config"]
    assert "tv" in val_kw["loss_config"]


def test_dspark_confidence_head_alpha(monkeypatch):
    args = _parse(monkeypatch, ["--confidence-head-alpha", "0.5"])
    train_kw, val_kw = DSparkDraftModel.get_trainer_kwargs(**vars(args))
    assert train_kw["confidence_head_alpha"] == 0.5
    assert val_kw["confidence_head_alpha"] == 0.5


def test_dspark_adaptive_and_confidence_cli(monkeypatch):
    args = _parse(
        monkeypatch,
        [
            "--adaptive-loss",
            "ssal",
            "--ssal-curriculum",
            "--confidence-length-alpha",
            "0.1",
            "--confidence-loss-weighting",
            "match-draft",
            "--first-error-focal-alpha",
            "0.3",
        ],
    )
    train_kw, val_kw = DSparkDraftModel.get_trainer_kwargs(**vars(args))
    assert train_kw["adaptive_loss"] == "ssal"
    assert train_kw["ssal_curriculum"] is True
    assert train_kw["confidence_length_alpha"] == 0.1
    assert train_kw["confidence_loss_weighting"] == "match-draft"
    assert train_kw["first_error_focal_alpha"] == 0.3
    assert "ssal_curriculum" not in val_kw
    assert val_kw["ssal_decay_weight"] == 0.0


@pytest.mark.parametrize(
    "flag",
    [
        "--correction-with-markov",
        "--dflash-context-residual",
        "--dflash-block-position-embedding",
        "--dflash-gated-layer-fusion",
        "--no-norm-before-fc",
        "--no-norm-output",
    ],
)
def test_removed_architecture_options_are_rejected(monkeypatch, flag):
    with pytest.raises(SystemExit):
        _parse(monkeypatch, [flag])


# ---------------------------------------------------------------------------
# Per-speculator-type defaults for draft_arch, norm_before_fc, norm_output
# ---------------------------------------------------------------------------


def test_dspark_defaults_to_qwen3_arch(monkeypatch):
    args = _parse(monkeypatch, ["--speculator-type", "dspark"])
    assert args.draft_arch == "qwen3"
