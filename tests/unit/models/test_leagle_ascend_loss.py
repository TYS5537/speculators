"""Contracts for the optional LEAGLE Ascend C loss."""

import os
from types import SimpleNamespace

import pytest
import torch

from speculators.models.leagle import ascend_loss
from speculators.models.leagle.teacher_cache import TeacherLookupPlan, cached_terms
from speculators.models.metrics import resolve_training_loss

from .test_leagle import make_model
from .test_leagle_training_diagnostics import packed_batch


def test_packed_tv_derivative():
    # The second and third entries tie. Selecting either full side gives
    # the wrong derivative when only some probabilities in a row are equal.
    logits = torch.zeros(3, 4, requires_grad=True)
    q = logits.softmax(-1)
    p = torch.tensor([[0.375, 0.25, 0.25, 0.125]]).expand_as(q)
    scale = torch.tensor([0.9, -0.1, 0.0])
    tv = 1 - torch.minimum(q, p).sum(-1)
    (expected,) = torch.autograd.grad(tv, logits, scale)
    weight = (q <= p).float() - 0.5 * (q == p).float()
    saved = (q * weight).sum(-1, keepdim=True)
    actual = -scale[:, None] * q * (weight - saved)
    torch.testing.assert_close(actual, expected)


def test_layout_guards():
    # Validate full-size layouts without allocating the vocabulary matrices.
    with torch.device("meta"):
        h = torch.empty(1, 512, 2560)
        w = torch.empty(151936, 2560, dtype=torch.bfloat16)
        p = torch.empty(1, 30, 151936)
        slots = torch.empty(512, dtype=torch.long)
        ids = torch.empty(1, 30, dtype=torch.long)
        supported = ascend_loss._supported_inputs
        assert supported(h, w, p, slots, ids)
        assert not supported(h, w, p.bfloat16(), slots, ids)
        assert not supported(h, w, p, slots.int(), ids)
        assert not supported(h, w, p, slots, ids[:, :-1])
        assert not supported(h, w, p, slots[:-1], ids)
        assert not supported(h, w, p, slots, ids.int())
        assert not supported(h, w.t().contiguous().t(), p, slots, ids)
        assert not supported(h, w.requires_grad_(), p, slots, ids)


def test_cpu_training_with_switch_set(monkeypatch):
    def reject_load(*_args):
        pytest.fail("CPU training must not load the Ascend library")

    monkeypatch.setattr(ascend_loss, "_load", reject_load)
    model = make_model(layers=1, loops=1, attention="sdpa").train()
    inputs = packed_batch()
    results = []
    for enabled in ("0", "1"):
        monkeypatch.setenv("LEAGLE_ASCEND_VECTOR_LOSS", enabled)
        model.zero_grad(set_to_none=True)
        torch.manual_seed(116)
        _, loss, _ = model(
            **inputs,
            ttt_steps=3,
            max_anchors=3,
            leagle_masked_head=True,
            leagle_chunked_loss=True,
            leagle_teacher_cache=True,
            leagle_cache_teacher_indices=True,
            leagle_teacher_cache_supervised=True,
            loss_config=resolve_training_loss(
                '{"tv":0.9,"ce":0.1}', loss_implementation="eager"
            ),
        )
        loss.backward()
        results.append((loss.detach(), [p.grad for p in model.parameters()]))
    torch.testing.assert_close(*results, rtol=0, atol=0)


@pytest.mark.skipif(
    os.environ.get("LEAGLE_ASCEND_VECTOR_LOSS") != "1",
    reason="Opt in after building the A3 library",
)
@pytest.mark.parametrize("rows", [1, 17, 512])
def test_vector_matches_eager_on_a3(rows):
    pytest.importorskip("torch_npu")
    npu = torch.get_device_module("npu")
    if (
        not npu.is_available()
        or npu.get_device_name(npu.current_device()) != "Ascend910_9372"
    ):
        pytest.skip("Requires Ascend A3")
    torch.manual_seed(512)
    w = torch.randn(151936, 2560, device="npu", dtype=torch.bfloat16) * 0.02
    h = torch.randn(1, rows, 2560, device="npu", requires_grad=True)
    scores = torch.randn(1, 11, 151936, device="npu", dtype=torch.bfloat16)
    p = scores.softmax(-1, dtype=torch.float32)
    ids = scores.argmax(-1)
    slots = torch.arange(rows, device="npu") % p.shape[1]
    config = resolve_training_loss('{"tv":0.9,"ce":0.1}', loss_implementation="eager")
    obj = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(leagle_block_size=1)),
        draft_weight=w,
        teacher_cache=SimpleNamespace(probs=p, ids=ids),
        checkpoint_chunks=True,
        collect_metrics=True,
        candidate_loss=None,
        shared_normalization=False,
        down_weight=None,
        loss_config=config,
    )
    plan = TeacherLookupPlan(rows, slots)
    with torch.autocast("npu", dtype=torch.bfloat16):
        logits = torch.nn.functional.linear(h.bfloat16(), w)
        expected, overlap = cached_terms(
            logits, p[:, slots], ids[:, slots], config, True
        )
        result = ascend_loss.try_vector_loss(obj, h, plan, None)
    assert result is not None
    actual, pred, target, acceptance, _ = result
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=2e-6)
    torch.testing.assert_close(actual[1].float(), expected[1].float(), rtol=0, atol=0)
    torch.testing.assert_close(pred, logits.argmax(-1))
    torch.testing.assert_close(target, ids[:, slots])
    torch.testing.assert_close(acceptance, overlap, rtol=0, atol=2e-6)
    scales = tuple(torch.randn_like(x) / rows for x in expected)
    (reference,) = torch.autograd.grad(expected, h, scales)
    (gradient,) = torch.autograd.grad(actual, h, scales)
    assert (gradient - reference).norm() <= 1e-7 + 0.001 * reference.norm()
