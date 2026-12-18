"""Training contracts shared by the two sparse teacher recipes."""

from unittest.mock import Mock

import pytest
import torch

from speculators.losses import resolve_loss_config
from speculators.models.eagle3.data import shift_batch
from speculators.models.leagle import masked_loss
from speculators.models.leagle.teacher_cache import cached_terms
from speculators.models.sparse_teacher import SparseTeacher
from speculators.train.data import CollateFn

from .test_leagle import make_model
from .test_leagle_training_diagnostics import packed_batch


def _sample():
    return {
        "input_ids": torch.arange(3),
        "position_ids": torch.arange(3),
        "hidden_states": torch.zeros(3, 6),
        "loss_mask": torch.ones(3),
        "lengths": torch.tensor([3]),
        "verifier_last_hidden_states": SparseTeacher(
            torch.tensor([0, 1, 3, 4]),
            torch.tensor([0, 3, 1, 2], dtype=torch.int32),
            torch.tensor([1.0, 0.7, 0.25, 0.98]),
            torch.tensor([0.0, 0.05, 0.02]),
            4,
        ),
    }


@pytest.mark.parametrize("length", [3, 6])
def test_pack_shift_truncation_and_masked_padding(length):
    batch = CollateFn(length, hidden_size=2, preprocess=shift_batch)(
        [_sample(), _sample()]
    )
    target = batch["verifier_last_hidden_states"].to("cpu", non_blocking=True)
    assert target.offsets.tolist() == [0, 2, 3, 5, 6, 7, 8][: length + 1]
    assert target.target_ids.tolist() == [[3, 2, 3, 2, 0, 0][:length]]
    assert target.probs.dtype == target.tail.dtype == torch.float32
    assert batch["document_ids"].tolist() == [[0, 0, 1, 1, -1, -1][:length]]
    selected = target.select(torch.tensor([1, 0, 1]))
    assert selected.ids.tolist() == [2, 3, 1, 2]
    assert selected.offsets.tolist() == [0, 1, 3, 4]
    torch.testing.assert_close(selected.tail, torch.tensor([0.02, 0.05, 0.02]))


def test_large_batch_replays_full_normalizer_with_differentiable_tail():
    teacher = SparseTeacher.pack([_sample()["verifier_last_hidden_states"]] * 100, 300)
    logits = torch.randn(1, 300, 4, requires_grad=True)
    result = teacher.evaluate(logits, {"ce": 1, "tv": 1})
    p = logits.softmax(-1).reshape(100, 3, 4)
    overlap = torch.stack(
        [
            p[:, 0, 0],
            p[:, 1, 3].clamp_max(0.7)
            + p[:, 1, 1].clamp_max(0.25)
            + (p[:, 1, 0] + p[:, 1, 2]).clamp_max(0.05),
            p[:, 2, 2].clamp_max(0.98) + (1 - p[:, 2, 2]).clamp_max(0.02),
        ],
        dim=1,
    ).view(1, -1)
    torch.testing.assert_close(result.overlap, overlap)
    torch.testing.assert_close(
        torch.autograd.grad(result.overlap.sum(), logits)[0],
        torch.autograd.grad(overlap.sum(), logits)[0],
    )
    with pytest.raises(ValueError, match="CE and TV"):
        teacher.evaluate(logits, {"kl_div": 1})


def _cpu_vector_loss(objective, hidden, plan, gradients):
    """Exercise fused dispatch and reductions with CPU reference arithmetic."""
    assert gradients is None
    assert plan.hits is None
    assert plan.misses is None
    cache = objective.teacher_cache
    logits = torch.nn.functional.linear(hidden, objective.draft_weight)
    labels = cache.ids[:, plan.slots]
    terms, overlap = cached_terms(
        logits, cache.probs[:, plan.slots], labels, objective.loss_config, True
    )
    return terms, logits.argmax(-1), labels, overlap, None


@pytest.mark.parametrize("masked", [False, True])
def test_leagle_full_support_reproduces_dense_trajectory_and_gradients(
    masked, monkeypatch
):
    torch.manual_seed(71)
    model = make_model(attention="sdpa").eval()
    inputs = packed_batch()
    dense = inputs.pop("verifier_last_hidden_states")
    with torch.no_grad():
        teacher = model.verifier_lm_head(model.verifier_norm(dense))
        probs, ids = teacher.softmax(-1).sort(descending=True)
        sparse = SparseTeacher(
            torch.arange(0, ids.numel() + 1, ids.shape[-1]),
            ids.int().flatten(),
            probs.flatten(),
            torch.zeros(teacher.shape[1]),
            teacher.shape[-1],
        )

    def evaluate(target, *, indexed=False):
        predictions, loss, metrics = model(
            **inputs,
            verifier_last_hidden_states=target,
            ttt_steps=3,
            loss_config=resolve_loss_config('{"ce":0.1,"tv":0.9}', "eager"),
            max_anchors=3 if masked else 0,
            leagle_masked_head=masked,
            leagle_teacher_cache=True,
            leagle_cache_teacher_indices=indexed,
            leagle_loss_chunk_size=2,
        )
        return (
            predictions,
            loss.detach(),
            metrics,
            torch.autograd.grad(loss, model.fc.weight),
        )

    expected = evaluate(dense)
    monkeypatch.setenv("LEAGLE_ASCEND_VECTOR_LOSS", "1")
    vector_loss = Mock(side_effect=_cpu_vector_loss)
    monkeypatch.setattr(masked_loss, "try_vector_loss", vector_loss)
    if masked:
        torch.testing.assert_close(evaluate(dense, indexed=True), expected)
        assert vector_loss.called
        vector_loss.reset_mock()
    model.verifier_norm.register_forward_pre_hook(
        lambda *_: pytest.fail("Top-K should bypass the target output projection")
    )
    torch.testing.assert_close(
        evaluate(sparse, indexed=masked), expected, atol=1e-5, rtol=1e-5
    )
    vector_loss.assert_not_called()
