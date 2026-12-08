"""Chunked DSpark training preserves the objective without saving full logits."""

import math
import weakref
from contextlib import nullcontext

import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional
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
from speculators.models.dspark import core as dspark_core
from speculators.models.dspark import metrics as dspark_metrics
from speculators.models.dspark.metrics import compute_metrics, compute_token_outputs
from speculators.proposals import GreedyTokenProposalConfig

_BLOCK = 15
_VOCAB = 97
_PRUNED_VOCAB = 53
_CE_TV = resolve_loss_config('{"ce": 0.1, "tv": 0.9}', "eager")


def _model_and_batch(
    tmp_path, *, pruned, head_type="vanilla", confidence=True, sample_from_anchor=True
):
    torch.manual_seed(71)
    verifier = tmp_path / "verifier"
    decoder = Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=_VOCAB,
        max_position_embeddings=128,
        _attn_implementation="eager",
    )
    decoder.save_pretrained(verifier)
    save_file(
        {
            "model.embed_tokens.weight": torch.randn(_VOCAB, 16),
            "lm_head.weight": torch.randn(_VOCAB, 16),
            "model.norm.weight": torch.ones(16),
        },
        verifier / "model.safetensors",
    )
    width = _PRUNED_VOCAB if pruned else _VOCAB
    config = DSparkSpeculatorConfig(
        transformer_layer_config=decoder,
        draft_vocab_size=width,
        block_size=_BLOCK,
        mask_token_id=0,
        aux_hidden_state_layer_ids=[0],
        markov_rank=0 if head_type == "none" else 4,
        markov_head_type="vanilla" if head_type == "none" else head_type,
        enable_confidence_head=confidence,
        confidence_head_with_markov=head_type != "none",
        sample_from_anchor=sample_from_anchor,
        speculators_config=SpeculatorsConfig.with_proposal(
            algorithm="dspark",
            proposal=GreedyTokenProposalConfig(speculative_tokens=_BLOCK),
            verifier=VerifierConfig(
                name_or_path=str(verifier), architectures=["Qwen3ForCausalLM"]
            ),
        ),
    )
    model = DSparkDraftModel(config)
    if pruned:
        model.load_vocab_mappings(
            torch.arange(_VOCAB) < width, torch.zeros(width, dtype=torch.long)
        )
    model.load_verifier_weights()
    batch = {
        "hidden_states": torch.randn(1, 76, 16),
        "input_ids": torch.randint(0, _VOCAB, (1, 76)),
        "loss_mask": torch.ones(1, 76),
        "verifier_last_hidden_states": torch.randn(1, 76, 16),
        "document_ids": torch.zeros(1, 76, dtype=torch.long),
        "max_anchors": 5,
        "gamma": 15.0,
        "loss_config": _CE_TV,
    }
    batch["loss_mask"][:, 9::7] = 0
    # Short packed documents make different blocks have unequal supervised counts.
    batch["document_ids"][:, 23:52] = 1
    batch["document_ids"][:, 52:] = 2
    return model, batch


def _forward_backward(model, batch, chunk_size, *, bf16=False):
    model.zero_grad(set_to_none=True)
    torch.manual_seed(123)
    context = torch.autocast("cpu", dtype=torch.bfloat16) if bf16 else nullcontext()
    with context:
        _, loss, metrics = model(**batch, loss_chunk_size=chunk_size)
    loss.backward()
    grads = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    return loss.detach(), metrics, grads


@pytest.mark.parametrize("pruned", [False, True])
@pytest.mark.parametrize(
    ("head_type", "confidence", "anchor", "weighting", "empty", "chunk_size", "bf16"),
    [
        ("vanilla", True, True, "fixed-exp-decay", False, 31, False),
        ("gated", True, False, "fixed-exp-decay", False, 7, False),
        ("rnn", True, True, "fixed-exp-decay", False, 31, False),
        ("none", True, True, "fixed-exp-decay", False, 31, False),
        ("vanilla", False, True, "fixed-exp-decay", False, 31, False),
        ("gated", True, True, "dpace", False, 31, False),
        ("rnn", True, False, "fixed-exp-decay", True, 7, False),
        ("vanilla", True, True, "fixed-exp-decay", False, 31, True),
    ],
)
def test_block15_chunked_loss_and_parameter_gradients_match_dense(
    tmp_path, pruned, head_type, confidence, anchor, weighting, empty, chunk_size, bf16
):
    model, batch = _model_and_batch(
        tmp_path,
        pruned=pruned,
        head_type=head_type,
        confidence=confidence,
        sample_from_anchor=anchor,
    )
    batch["per_position_loss_weight"] = weighting
    if weighting == "dpace":
        batch["loss_config"] = resolve_loss_config("ce", "eager")
    if empty:
        batch["loss_mask"].zero_()
    dense_loss, dense_metrics, dense_grads = _forward_backward(
        model, batch, 0, bf16=bf16
    )
    if bf16 or head_type == "gated":
        model.set_activation_checkpointing(True)
    loss, metrics, grads = _forward_backward(model, batch, chunk_size, bf16=bf16)
    tolerance = {"atol": 2e-5, "rtol": 2e-3} if bf16 else {"atol": 1e-6, "rtol": 1e-5}
    torch.testing.assert_close(loss, dense_loss, **tolerance)
    assert metrics.keys() == dense_metrics.keys()
    for name, expected in dense_metrics.items():
        torch.testing.assert_close(metrics[name], expected, **tolerance, msg=name)
    assert grads.keys() == dense_grads.keys()
    for name, expected in dense_grads.items():
        if bf16 and torch.count_nonzero(expected):
            # Each chunk rounds its projection-weight gradient in BF16 before
            # accumulation; the dense GEMM rounds once after summing all rows.
            error = (grads[name] - expected).abs()
            precision = torch.finfo(torch.bfloat16).eps
            assert error.max() <= precision * expected.abs().max(), name
            assert error.norm() <= precision * expected.norm(), name
        else:
            torch.testing.assert_close(grads[name], expected, **tolerance, msg=name)
    if empty:
        assert loss.item() == 0
        assert all(torch.count_nonzero(grad) == 0 for grad in grads.values())
    else:
        assert any(grad.abs().sum() > 0 for grad in grads.values())


def _storage_id(tensor):
    return tensor.untyped_storage().data_ptr()


@pytest.mark.parametrize("pruned", [False, True])
@pytest.mark.parametrize("chunk_size", [7, 31])
def test_chunked_projection_bounds_and_checkpoint_saved_tensors(
    tmp_path, pruned, chunk_size
):
    model, batch = _model_and_batch(tmp_path, pruned=pruned)
    allowed_storage = {
        _storage_id(tensor)
        for tensor in [*model.parameters(), *model.buffers(), *batch.values()]
        if isinstance(tensor, torch.Tensor)
    }
    saved_vocab_tensors = []

    def pack(tensor):
        if (
            tensor.ndim >= 2
            and tensor.shape[-1] in {_VOCAB, _PRUNED_VOCAB}
            and _storage_id(tensor) not in allowed_storage
        ):
            saved_vocab_tensors.append(tuple(tensor.shape))
        return tensor

    # The dense control verifies detection of retained logits/probabilities.
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        _forward_backward(model, batch, 0)
    assert saved_vocab_tensors
    saved_vocab_tensors.clear()
    calls = {"teacher": [], "draft": [], "markov": []}
    heads = {
        "teacher": model.verifier_lm_head,
        "draft": model.lm_head,
        "markov": model.markov_head.markov_w2,
    }
    handles = []
    for name, head in heads.items():

        def record(_module, args, *, name=name):
            calls[name].append(math.prod(args[0].shape[:-1]))

        handles.append(head.register_forward_pre_hook(record))
    try:
        model.zero_grad(set_to_none=True)
        torch.manual_seed(123)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            _, loss, _ = model(**batch, loss_chunk_size=chunk_size)
        assert not saved_vocab_tensors, saved_vocab_tensors
        forward_calls = {name: len(rows) for name, rows in calls.items()}
        row_bound = max(1, chunk_size // _BLOCK) * _BLOCK
        for name, rows in calls.items():
            assert rows, name
            assert max(rows) <= row_bound, (name, rows)
            assert sum(rows) == batch["max_anchors"] * _BLOCK, (name, rows)
        loss.backward()
        for name, rows in calls.items():
            assert len(rows) > forward_calls[name], (name, rows)
            assert max(rows) <= row_bound, (name, rows)
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.parametrize("pruned", [False, True])
@pytest.mark.parametrize(("ce_weight", "tv_weight"), [(0.1, 0.9), (0.31, 0.69)])
def test_token_outputs_preserve_independent_tv_formula_and_coefficients(
    pruned, ce_weight, tv_weight
):
    generator = torch.Generator().manual_seed(99)
    logits = torch.randn(1, 30, 17, generator=generator, requires_grad=True)
    targets = torch.randn(1, 30, 17, generator=generator)
    confidence = torch.randn(1, 30, generator=generator, requires_grad=True)
    mask = torch.ones(1, 30)
    mask[:, 5::4] = 0
    normalizer = targets.float().logsumexp(-1) + 2 if pruned else None
    kwargs = {
        "target_log_normalizer": normalizer,
        "target_argmax_ids": torch.full((1, 30), -1, dtype=torch.long)
        if pruned
        else None,
    }
    config = resolve_loss_config(f'{{"ce": {ce_weight}, "tv": {tv_weight}}}', "eager")
    outputs = compute_token_outputs(logits, targets, config, **kwargs)
    actual, _ = compute_metrics(
        None,
        None,
        confidence,
        mask,
        _BLOCK,
        loss_config=config,
        gamma=15.0,
        token_outputs=outputs,
    )
    draft_p = logits.float().softmax(-1)
    target_p = targets.float().softmax(-1)
    tv = 1.0 - torch.minimum(draft_p, target_p).sum(-1)
    ce = functional.cross_entropy(
        logits.reshape(-1, 17), targets.argmax(-1).reshape(-1), reduction="none"
    ).reshape(1, 30)
    acceptance_target = (
        (targets.float() - normalizer.unsqueeze(-1)).exp() if pruned else target_p
    )
    acceptance = torch.minimum(draft_p, acceptance_target).sum(-1).detach()
    bce = functional.binary_cross_entropy_with_logits(
        confidence, acceptance, reduction="none"
    )
    decay = torch.exp(-(torch.arange(30) % _BLOCK).float() / 15).unsqueeze(0)
    draft_denominator = mask.sum() + 1e-5
    confidence_denominator = mask.sum() + 1e-8
    expected = (
        ce_weight * (ce * mask * decay).sum() / draft_denominator
        + tv_weight * (tv * mask * decay).sum() / draft_denominator
        + (bce * mask * decay).sum() / confidence_denominator
    )
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-6)
    actual_grads = torch.autograd.grad(actual, (logits, confidence), retain_graph=True)
    expected_grads = torch.autograd.grad(expected, (logits, confidence))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize("pruned", [False, True])
def test_chunked_block15_optimizer_and_checkpoint_roundtrip(tmp_path, pruned):
    model, batch = _model_and_batch(tmp_path, pruned=pruned)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    _, _, grads = _forward_backward(model, batch, 31)
    assert all(torch.isfinite(grad).all() for grad in grads.values())
    optimizer.step()
    checkpoint = tmp_path / "draft"
    model.save_pretrained(checkpoint)
    config = SpeculatorModelConfig.from_pretrained(checkpoint, local_files_only=True)
    config.transformer_layer_config._attn_implementation = "eager"
    loaded = SpeculatorModel.from_pretrained(
        checkpoint, config=config, local_files_only=True
    )
    assert loaded.config.block_size == _BLOCK
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], tensor)
    model.eval()
    loaded.eval()
    torch.manual_seed(123)
    with torch.no_grad():
        expected = model(**batch, loss_chunk_size=31)[1]
        torch.manual_seed(123)
        actual = loaded(**batch, loss_chunk_size=31)[1]
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("pruned", [False, True])
def test_chunk_probabilities_are_released_before_global_metrics(
    tmp_path, monkeypatch, pruned
):
    model, batch = _model_and_batch(tmp_path, pruned=pruned)
    probabilities = []
    original_softmax = functional.softmax
    original_metrics = dspark_core.compute_metrics
    metrics_calls = []

    def track_softmax(*args, **kwargs):
        result = original_softmax(*args, **kwargs)
        if result.ndim >= 2 and result.shape[-1] in {_VOCAB, _PRUNED_VOCAB}:
            probabilities.append(weakref.ref(result))
        return result

    def check_lifetime(*args, **kwargs):
        assert probabilities
        assert all(reference() is None for reference in probabilities)
        metrics_calls.append(True)
        return original_metrics(*args, **kwargs)

    monkeypatch.setattr(functional, "softmax", track_softmax)
    monkeypatch.setattr(dspark_metrics, "softmax", track_softmax)
    monkeypatch.setattr(dspark_core, "compute_metrics", check_lifetime)
    torch.manual_seed(123)
    _, loss, _ = model(**batch, loss_chunk_size=31)
    assert len(metrics_calls) == 1
    assert all(reference() is None for reference in probabilities)
    loss.backward()
    assert all(reference() is None for reference in probabilities)
