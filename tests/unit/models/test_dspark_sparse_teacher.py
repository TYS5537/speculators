"""Adaptive teacher rows must follow DSpark anchors, losses and diagnostics."""

import pytest
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from speculators.models.dspark.metrics import compute_metrics
from speculators.models.metrics import position_weights, resolve_loss_config
from speculators.models.sparse_teacher import SparseTeacher
from tests.unit.models.test_dflash_targets import _tiny_model


def _full_teacher(logits):
    probs, ids = logits.softmax(-1).sort(descending=True)
    size = logits.shape[-1]
    return SparseTeacher(
        torch.arange(0, ids.numel() + 1, size),
        ids.int().flatten(),
        probs.flatten(),
        torch.zeros(logits.shape[1]),
        size,
    )


@pytest.mark.parametrize("sample_from_anchor", [True, False])
def test_sparse_anchors_bypass_teacher_projection(sample_from_anchor):
    model = _tiny_model(sample_from_anchor)
    teacher = _full_teacher(torch.randn(1, 32, 64))

    def unexpected_projection(*_args):
        pytest.fail("Precomputed probabilities were projected as hidden states")

    model.verifier_norm.register_forward_pre_hook(unexpected_projection)
    model.verifier_lm_head.register_forward_pre_hook(unexpected_projection)
    args = (
        torch.randn(1, 32, 32),
        torch.arange(32).unsqueeze(0),
        torch.ones(1, 32),
        teacher,
        torch.zeros(1, 32, dtype=torch.long),
    )
    _, _, selected, _, indices, normalizer, argmax = model._backbone_forward(
        *args, max_anchors=8
    )
    rows = indices if sample_from_anchor else (indices - 1) % 32
    assert normalizer is argmax is None
    torch.testing.assert_close(selected.target_ids, teacher.target_ids[:, rows])
    torch.testing.assert_close(
        selected.probs.view(-1, 64), teacher.probs.view(-1, 64)[rows]
    )
    model.use_draft_vocab = True
    with pytest.raises(ValueError, match="full vocabulary"):
        model._backbone_forward(*args, max_anchors=8)


@pytest.mark.parametrize("sample_from_anchor", [True, False])
@pytest.mark.parametrize("adaptive", ["none", "cat", "ssal", "dpace"])
def test_full_sparse_support_matches_dense_metrics_and_gradients(
    sample_from_anchor, adaptive
):
    rng = torch.Generator().manual_seed(3)
    dense = torch.randn(1, 8, 17, generator=rng)
    logits = torch.randn(1, 8, 17, generator=rng, requires_grad=True)
    confidence = torch.randn(1, 8, generator=rng, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 0, 1, 1, 0, 0]])
    if not sample_from_anchor:
        mask[:, ::4] = 0
    dpace = adaptive == "dpace"
    config = resolve_loss_config("ce" if dpace else '{"ce":0.1,"tv":0.9}')
    base = torch.randn(1, 8, 17, generator=rng)

    def run(targets):
        loss, metrics = compute_metrics(
            logits,
            targets,
            confidence,
            mask,
            block_size=4,
            loss_config=config,
            base_logits=base,
            rollout_logits=base.flip(-1),
            collaboration_base_logits=base.roll(1, dims=-1),
            confidence_length_alpha=0.2,
            first_error_focal_alpha=0.4,
            adaptive_loss="none" if dpace else adaptive,
            ssal_decay_weight=0.2,
            per_position_loss_weight="dpace" if dpace else "fixed-exp-decay",
            sample_from_anchor=sample_from_anchor,
        )
        return loss, metrics, torch.autograd.grad(loss, (logits, confidence))

    torch.testing.assert_close(run(_full_teacher(dense)), run(dense))


def test_ragged_teacher_uses_tail_for_loss_and_detached_confidence_labels():
    targets = SparseTeacher(
        torch.tensor([0, 1, 3]),
        torch.tensor([1, 0, 2], dtype=torch.int32),
        torch.tensor([0.8, 0.55, 0.4]),
        torch.tensor([0.2, 0.05]),
        4,
    )
    logits = (
        torch.tensor([[[0.02, 0.9, 0.04, 0.04], [0.6, 0.2, 0.1, 0.1]]])
        .log()
        .requires_grad_()
    )
    confidence = torch.tensor([[0.4, 0.6]], requires_grad=True)
    mask = torch.ones(1, 2)
    loss, metrics = compute_metrics(
        logits, targets, confidence, mask, 2, resolve_loss_config("tv")
    )
    q = logits.softmax(-1)
    # Row 0 matches teacher's head and draft's tail. Row 1 matches teacher
    # tokens 0 and tail, plus the draft probability for token 2.
    overlap = torch.stack(
        (0.8 + q[:, 0, [0, 2, 3]].sum(-1), 0.55 + q[:, 1, 2] + 0.05), dim=1
    )
    weights = position_weights(torch.arange(2.0).unsqueeze(0), 2, 7.0)
    bce = binary_cross_entropy_with_logits(
        confidence, overlap.detach(), reduction="none"
    )
    reference = ((1 - overlap + bce) * weights).mean()
    torch.testing.assert_close(metrics["accept_rate_sum"], overlap.sum())
    torch.testing.assert_close(loss, reference)
    torch.testing.assert_close(
        torch.autograd.grad(loss, (logits, confidence)),
        torch.autograd.grad(reference, (logits, confidence)),
    )
