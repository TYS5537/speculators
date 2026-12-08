"""Changing DSpark block length for a new run preserves pretrained parameters."""

import argparse
import hashlib
import logging

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3Config

from speculators import (
    DSparkDraftModel,
    DSparkSpeculatorConfig,
    SpeculatorModel,
    SpeculatorModelConfig,
    SpeculatorsConfig,
    VerifierConfig,
)
from speculators.losses import resolve_loss_config
from speculators.proposals import GreedyTokenProposalConfig
from speculators.train.config import TrainConfig
from speculators.train.model_config import reconcile_pretrained_config_args
from speculators.train.model_init import build_draft_model

_LOGGER = logging.getLogger(__name__)


def _config(verifier="verifier", draft_vocab_size=32):
    decoder = Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=32,
        max_position_embeddings=128,
        _attn_implementation="eager",
    )
    return DSparkSpeculatorConfig(
        transformer_layer_config=decoder,
        draft_vocab_size=draft_vocab_size,
        block_size=7,
        mask_token_id=0,
        aux_hidden_state_layer_ids=[0],
        markov_rank=4,
        markov_head_type="vanilla",
        enable_confidence_head=True,
        confidence_head_with_markov=True,
        speculators_config=SpeculatorsConfig.with_proposal(
            algorithm="dspark",
            proposal=GreedyTokenProposalConfig(speculative_tokens=7),
            verifier=VerifierConfig(
                name_or_path=str(verifier), architectures=["Qwen3ForCausalLM"]
            ),
        ),
    )


def _args(*, size=15, fresh=True, provided=None, **extra):
    return argparse.Namespace(
        block_size=size,
        no_resume_from_checkpoint=fresh,
        _provided_model_config_dests={"block_size"} if provided is None else provided,
        **extra,
    )


@pytest.mark.parametrize("fresh", [None, False])
def test_changing_block_size_requires_a_new_run(fresh):
    config = _config()
    args = _args(fresh=fresh)
    if fresh is None:
        del args.no_resume_from_checkpoint
    with pytest.raises(ValueError, match="block-size"):
        reconcile_pretrained_config_args(args, config, logger=_LOGGER)
    assert config.block_size == 7
    assert args.block_size == 15


@pytest.mark.parametrize("size", [1, 7, 15, 31])
def test_explicit_positive_block_size_is_synchronized_for_finetuning(size):
    config = _config()
    args = _args(size=size)
    reconcile_pretrained_config_args(args, config, logger=_LOGGER)
    assert config.block_size == args.block_size == size
    assert config.speculators_config.proposal_methods[0].speculative_tokens == size


def test_unspecified_block_size_inherits_checkpoint_even_in_new_run():
    config = _config()
    args = _args(provided=set())
    reconcile_pretrained_config_args(args, config, logger=_LOGGER)
    assert config.block_size == args.block_size == 7


@pytest.mark.parametrize("size", [0, -1, 1.5, True, "15"])
def test_block_override_requires_a_positive_integer(size):
    config = _config()
    args = _args(size=size)
    with pytest.raises(ValueError, match="block-size|positive integer"):
        reconcile_pretrained_config_args(args, config, logger=_LOGGER)
    assert config.block_size == 7


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("markov_rank", 8),
        ("markov_head_type", "gated"),
        ("enable_confidence_head", False),
        ("confidence_head_with_markov", False),
        ("sample_from_anchor", False),
    ],
)
def test_block_finetuning_does_not_allow_other_architecture_changes(field, value):
    config = _config()
    before = config.to_dict()
    args = _args(provided={"block_size", field}, **{field: value})
    with pytest.raises(ValueError, match=field.replace("_", "-")):
        reconcile_pretrained_config_args(args, config, logger=_LOGGER)
    # Validation must finish before any allowed block-size mutation is applied.
    assert config.to_dict() == before
    assert args.block_size == 15


def _parse(checkpoint, verifier, *extra):
    config = TrainConfig.resolve(
        [
            "--verifier-name-or-path",
            str(verifier),
            "--from-pretrained",
            str(checkpoint),
            "--draft-attn-impl",
            "eager",
            *extra,
        ]
    )
    args = argparse.Namespace(**config.flatten())
    args._provided_model_config_dests = {
        name for name, source in config.provenance.items() if source != "default"
    }
    return config, args


def test_typed_config_preserves_explicit_block_size_and_new_run_flag():
    config, args = _parse(
        "checkpoint-bs7",
        "local-verifier",
        "--block-size",
        "15",
        "--no-resume-from-checkpoint",
    )
    assert config.draft.from_pretrained == "checkpoint-bs7"
    assert args.block_size == 15
    assert args.no_resume_from_checkpoint is True
    assert "block_size" in args._provided_model_config_dests
    assert args.markov_rank == 256
    # Unspecified architectural defaults must be inherited from the checkpoint.
    saved = _config()
    reconcile_pretrained_config_args(args, saved, logger=_LOGGER)
    assert saved.block_size == args.block_size == 15
    assert args.markov_rank == saved.markov_rank == 4


def _checkpoint_digests(directory):
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in directory.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("draft_vocab_size", [16, 32])
@pytest.mark.parametrize("checkpoint_dtype", [torch.float32, torch.bfloat16])
def test_real_bs7_checkpoint_finetunes_as_bs15_and_reloads(
    tmp_path, draft_vocab_size, checkpoint_dtype
):
    torch.manual_seed(64)
    verifier = tmp_path / "verifier"
    source_config = _config(verifier, draft_vocab_size)
    source_config.transformer_layer_config.save_pretrained(verifier)
    save_file(
        {
            "model.embed_tokens.weight": torch.randn(32, 16).to(checkpoint_dtype),
            "lm_head.weight": torch.randn(32, 16).to(checkpoint_dtype),
            "model.norm.weight": torch.ones(16).to(checkpoint_dtype),
        },
        verifier / "model.safetensors",
    )
    source = DSparkDraftModel(source_config)
    t2d = torch.arange(32) < draft_vocab_size if draft_vocab_size < 32 else None
    d2t = torch.zeros(draft_vocab_size, dtype=torch.long) if t2d is not None else None
    source.load_vocab_mappings(t2d, d2t)
    source.load_verifier_weights()
    source.to(dtype=checkpoint_dtype)
    checkpoint = tmp_path / "checkpoint-bs7"
    source.save_pretrained(checkpoint)
    source_digests = _checkpoint_digests(checkpoint)
    stored = load_file(checkpoint / "model.safetensors")
    assert stored["markov_head.markov_w2.weight"].dtype == checkpoint_dtype
    assert stored["confidence_head.proj.weight"].dtype == checkpoint_dtype
    assert all(
        value.dtype == checkpoint_dtype
        for value in stored.values()
        if value.is_floating_point()
    )
    assert (
        SpeculatorModelConfig.from_pretrained(
            checkpoint, local_files_only=True
        ).block_size
        == 7
    )

    _, args = _parse(
        checkpoint, verifier, "--block-size", "15", "--no-resume-from-checkpoint"
    )
    model = build_draft_model(args, DSparkDraftModel, t2d, d2t, draft_vocab_size)
    assert isinstance(model, DSparkDraftModel)
    assert args.block_size == model.block_size == model.config.block_size == 15
    assert model.config.speculators_config.proposal_methods[0].speculative_tokens == 15
    assert source.state_dict().keys() == model.state_dict().keys()
    for name, value in source.state_dict().items():
        expected = value.float() if value.is_floating_point() else value
        torch.testing.assert_close(
            model.state_dict()[name], expected, rtol=0, atol=0, msg=name
        )
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
    for head in (model.markov_head, model.confidence_head):
        assert head is not None
        assert all(parameter.requires_grad for parameter in head.parameters())
    # The source checkpoint is an immutable initializer, not a resumed run.
    assert (
        SpeculatorModelConfig.from_pretrained(
            checkpoint, local_files_only=True
        ).block_size
        == 7
    )

    batch = {
        "hidden_states": torch.randn(1, 48, 16),
        "input_ids": torch.randint(0, 32, (1, 48)),
        "loss_mask": torch.ones(1, 48),
        "verifier_last_hidden_states": torch.randn(1, 48, 16),
        "document_ids": torch.zeros(1, 48, dtype=torch.long),
        "max_anchors": 3,
        "loss_chunk_size": 15,
        "gamma": 15.0,
        "loss_config": resolve_loss_config('{"ce": 0.1, "tv": 0.9}', "eager"),
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    confidence_output_dtypes = []
    handle = model.confidence_head.register_forward_hook(
        lambda _module, _args, output: confidence_output_dtypes.append(output.dtype)
    )
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            _, loss, _ = model(**batch)
    finally:
        handle.remove()
    assert confidence_output_dtypes == [torch.bfloat16]
    assert torch.isfinite(loss)
    loss.backward()
    trainable_parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    for name, parameter in trainable_parameters.items():
        assert parameter.grad is not None, name
        assert parameter.grad.dtype == torch.float32, name
    for prefix in ("layers.", "markov_head.", "confidence_head."):
        gradients = [
            parameter.grad
            for name, parameter in model.named_parameters()
            if name.startswith(prefix) and parameter.grad is not None
        ]
        assert gradients, prefix
        assert all(torch.isfinite(grad).all() for grad in gradients), prefix
        assert any(grad.abs().sum() > 0 for grad in gradients), prefix
    optimizer.step()
    for name, parameter in trainable_parameters.items():
        state = optimizer.state[parameter]
        for moment in ("exp_avg", "exp_avg_sq"):
            assert state[moment].dtype == torch.float32, (name, moment)
            assert torch.isfinite(state[moment]).all(), (name, moment)
    assert any(
        not torch.equal(value, source.state_dict()[name])
        for name, value in model.state_dict().items()
    )
    destination = tmp_path / "checkpoint-bs15"
    model.save_pretrained(destination)
    saved = SpeculatorModelConfig.from_pretrained(destination, local_files_only=True)
    assert saved.block_size == 15
    assert saved.speculators_config.proposal_methods[0].speculative_tokens == 15
    saved.transformer_layer_config._attn_implementation = "eager"
    restored = SpeculatorModel.from_pretrained(
        destination, config=saved, local_files_only=True
    )
    assert restored.block_size == restored.config.block_size == 15
    assert (
        restored.config.speculators_config.proposal_methods[0].speculative_tokens == 15
    )
    for name, value in model.state_dict().items():
        torch.testing.assert_close(
            restored.state_dict()[name], value, rtol=0, atol=0, msg=name
        )
    model.eval()
    restored.eval()
    with torch.no_grad():
        torch.manual_seed(19)
        expected = model(**batch)[1]
        torch.manual_seed(19)
        actual = restored(**batch)[1]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert _checkpoint_digests(checkpoint) == source_digests


def test_context_only_anchor_keeps_its_semantics_when_resizing_blocks():
    config = _config()
    config.sample_from_anchor = False
    config.speculators_config.proposal_methods[0].speculative_tokens = 6
    args = _args(sample_from_anchor=True)
    reconcile_pretrained_config_args(args, config, logger=_LOGGER)
    assert args.block_size == config.block_size == 15
    assert args.sample_from_anchor is False
    assert config.sample_from_anchor is False
    assert config.speculators_config.proposal_methods[0].speculative_tokens == 14


def test_context_only_anchor_requires_at_least_one_draft_token():
    config = _config()
    config.sample_from_anchor = False
    config.speculators_config.proposal_methods[0].speculative_tokens = 6
    before = config.to_dict()
    with pytest.raises(ValueError, match="at least 2"):
        reconcile_pretrained_config_args(_args(size=1), config, logger=_LOGGER)
    assert config.to_dict() == before
