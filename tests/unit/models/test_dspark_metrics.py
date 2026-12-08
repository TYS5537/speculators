"""Unit tests for the DSpark loss and metrics."""

from functools import partial

import pytest
import torch

from speculators.losses import resolve_loss_config
from speculators.losses.eager import tv_loss
from speculators.models.dspark.core import DSparkDraftModel
from speculators.models.dspark.metrics import compute_metrics as _compute_metrics
from speculators.models.dspark.model_definitions import ConfidenceHead

compute_metrics = partial(_compute_metrics, tv_loss_fn=tv_loss)
_DEFAULT_LOSS = resolve_loss_config('{"ce": 0.1, "tv": 0.9}', "eager")


def _ids_to_logits(ids: torch.Tensor, vocab_size: int) -> torch.Tensor:
    logits = torch.zeros(*ids.shape, vocab_size)
    logits.scatter_(-1, ids.unsqueeze(-1), 100.0)
    return logits


class TestComputeMetrics:
    def test_empty_loss_mask_keeps_backward_graph_with_zero_gradients(self):
        logits = torch.randn(1, 8, 16, requires_grad=True)
        targets = torch.randn(1, 8, 16)
        confidence_logits = torch.randn(1, 8, requires_grad=True)
        loss_mask = torch.zeros(1, 8)

        loss, _ = compute_metrics(
            logits,
            targets,
            confidence_logits,
            loss_mask,
            block_size=2,
            loss_config=_DEFAULT_LOSS,
        )
        loss.backward()

        assert loss.item() == 0
        assert logits.grad is not None
        assert confidence_logits.grad is not None
        assert torch.count_nonzero(logits.grad) == 0
        assert torch.count_nonzero(confidence_logits.grad) == 0

    def test_perfect_draft_low_loss_high_accept(self):
        # block_size=2; with sample_from_anchor=False, position 0 is the anchor
        # (masked) and position 1 supervised.
        ids = torch.tensor([[0, 1, 0, 2]])
        logits = _ids_to_logits(ids, 8)
        targets = logits.clone()
        loss_mask = torch.tensor([[0, 1, 0, 1]], dtype=torch.float32)
        loss, metrics = compute_metrics(
            logits,
            targets,
            None,
            loss_mask,
            2,
            gamma=4.0,
            loss_config=_DEFAULT_LOSS,
            sample_from_anchor=False,
        )
        assert torch.isfinite(loss)
        # Matching distributions -> CE/TV ~ 0 and acceptance ~ 1.
        assert float(loss) < 1e-2
        accept = metrics["accept_rate_sum"] / metrics["accept_rate_total"]
        assert float(accept) > 0.99
        # One draft slot per block accepted w.p. ~1, plus the bonus token -> ~2.
        accept_len = metrics["accept_len_sum"] / metrics["accept_len_total"]
        assert abs(float(accept_len) - 2.0) < 1e-2
        eal = metrics["eal_sum"] / metrics["eal_total"]
        assert abs(float(eal) - 2.0) < 1e-2

    def test_perfect_draft_anchor_sampled_includes_slot0(self):
        # sample_from_anchor=True (default): slot 0 is the first real prediction,
        # so every position is supervised and accept_len counts all draft slots.
        ids = torch.tensor([[0, 1, 0, 2]])
        logits = _ids_to_logits(ids, 8)
        targets = logits.clone()
        loss_mask = torch.ones(1, 4, dtype=torch.float32)
        loss, metrics = compute_metrics(
            logits,
            targets,
            None,
            loss_mask,
            2,
            gamma=4.0,
            loss_config=_DEFAULT_LOSS,
        )
        assert torch.isfinite(loss)
        assert float(loss) < 1e-2
        accept = metrics["accept_rate_sum"] / metrics["accept_rate_total"]
        assert float(accept) > 0.99
        # Two draft slots per block accepted w.p. ~1, plus the bonus token -> ~3.
        accept_len = metrics["accept_len_sum"] / metrics["accept_len_total"]
        assert abs(float(accept_len) - 3.0) < 1e-2
        eal = metrics["eal_sum"] / metrics["eal_total"]
        assert abs(float(eal) - 3.0) < 1e-2

    def test_accept_rate_equals_softmax_overlap(self):
        """accept_rate (now 1 - tv) matches the explicit softmax-overlap formula."""
        torch.manual_seed(0)
        logits = torch.randn(1, 4, 32) * 3
        targets = torch.randn(1, 4, 32) * 3
        loss_mask = torch.ones(1, 4, dtype=torch.float32)
        _, metrics = compute_metrics(
            logits, targets, None, loss_mask, 2, loss_config=_DEFAULT_LOSS
        )
        draft_p = torch.softmax(logits.float(), dim=-1)
        target_p = torch.softmax(targets.float(), dim=-1)
        overlap = torch.minimum(draft_p, target_p).sum(dim=-1)
        assert torch.isclose(metrics["accept_rate_sum"], overlap.sum(), atol=1e-5)

    def test_confidence_target_is_overlap(self):
        # When draft == target, accept rate == 1, so a confidence logit that is
        # very positive (sigmoid -> 1) yields ~zero abs error.
        ids = torch.tensor([[0, 1, 0, 2]])
        logits = _ids_to_logits(ids, 8)
        targets = logits.clone()
        loss_mask = torch.tensor([[0, 1, 0, 1]], dtype=torch.float32)
        confidence_logits = torch.full((1, 4), 20.0)  # sigmoid ~ 1.0
        _, metrics = compute_metrics(
            logits,
            targets,
            confidence_logits,
            loss_mask,
            block_size=2,
            gamma=4.0,
            loss_config=_DEFAULT_LOSS,
        )
        abs_err = (
            metrics["confidence_abs_error_sum"] / metrics["confidence_abs_error_total"]
        )
        assert float(abs_err) < 1e-2
        assert "confidence_loss_sum" in metrics

    def test_confidence_term_changes_loss(self):
        ids = torch.tensor([[0, 1, 0, 2]])
        logits = _ids_to_logits(ids, 8)
        targets = _ids_to_logits(torch.tensor([[0, 3, 0, 4]]), 8)
        loss_mask = torch.tensor([[0, 1, 0, 1]], dtype=torch.float32)
        loss_no_conf, _ = compute_metrics(
            logits,
            targets,
            None,
            loss_mask,
            block_size=2,
            loss_config=_DEFAULT_LOSS,
        )
        # A badly-calibrated confidence head (predicts accept~1 when accept~0)
        # must add positive BCE on top of the base loss.
        confidence_logits = torch.full((1, 4), 20.0)
        loss_conf, _ = compute_metrics(
            logits,
            targets,
            confidence_logits,
            loss_mask,
            block_size=2,
            loss_config=_DEFAULT_LOSS,
            confidence_head_alpha=1.0,
        )
        assert float(loss_conf) > float(loss_no_conf)

    def test_confidence_cumprod_bias_sign(self):
        # Draft != target so accept rate is ~0; an over-confident head (predicts
        # accept ~1) must show a positive cumulative-product calibration bias.
        # sample_from_anchor=False: position 0 is the anchor (masked).
        ids = torch.tensor([[0, 1, 0, 2]])
        logits = _ids_to_logits(ids, 8)
        targets = _ids_to_logits(torch.tensor([[0, 3, 0, 4]]), 8)
        loss_mask = torch.tensor([[0, 1, 0, 1]], dtype=torch.float32)
        confidence_logits = torch.full((1, 4), 20.0)  # sigmoid ~ 1.0
        _, metrics = compute_metrics(
            logits,
            targets,
            confidence_logits,
            loss_mask,
            block_size=2,
            loss_config=_DEFAULT_LOSS,
            sample_from_anchor=False,
        )
        bias = (
            metrics["confidence_cumprod_bias_sum"]
            / metrics["confidence_cumprod_bias_total"]
        )
        assert float(bias) > 0.5

    def test_alpha_weighting(self):
        ids = torch.tensor([[0, 1, 0, 2]])
        logits = _ids_to_logits(ids, 8)
        targets = _ids_to_logits(torch.tensor([[0, 3, 0, 4]]), 8)
        loss_mask = torch.tensor([[0, 1, 0, 1]], dtype=torch.float32)
        loss_small, _ = compute_metrics(
            logits,
            targets,
            None,
            loss_mask,
            block_size=2,
            loss_config=resolve_loss_config('{"tv": 0.1}', "eager"),
        )
        loss_large, _ = compute_metrics(
            logits,
            targets,
            None,
            loss_mask,
            block_size=2,
            loss_config=resolve_loss_config('{"tv": 1.0}', "eager"),
        )
        assert float(loss_large) > float(loss_small)

    def test_metric_keys_present(self):
        ids = torch.tensor([[0, 1, 0, 2]])
        logits = _ids_to_logits(ids, 8)
        targets = logits.clone()
        loss_mask = torch.tensor([[0, 1, 0, 1]], dtype=torch.float32)
        _, metrics = compute_metrics(
            logits,
            targets,
            torch.zeros(1, 4),
            loss_mask,
            block_size=2,
            loss_config=_DEFAULT_LOSS,
        )
        for key in (
            "loss_sum",
            "loss_total",
            "ce_loss_sum",
            "tv_loss_sum",
            "full_acc_sum",
            "full_acc_total",
            "position_1_acc_sum",
            "accept_len_sum",
            "accept_len_total",
            "confidence_cumprod_bias_sum",
        ):
            assert key in metrics
        # all metric values must be tensors (so dist.reduce works in the trainer)
        assert all(torch.is_tensor(v) for v in metrics.values())


@pytest.mark.parametrize("sample_from_anchor", [False, True])
@pytest.mark.parametrize("position_weight", ["fixed-exp-decay", "dpace"])
def test_base_diagnostics_preserve_markov_loss_and_gradients(
    sample_from_anchor, position_weight
):
    generator = torch.Generator().manual_seed(83)
    values = torch.randn(1, 8, 5, generator=generator)
    targets = torch.randn(1, 8, 5, generator=generator)
    confidence_values = torch.randn(1, 8, generator=generator)
    base = torch.randn(1, 8, 5, generator=generator, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 0, 1, 1, 0, 0]], dtype=torch.float32)
    if not sample_from_anchor:
        mask[:, ::4] = 0
    loss_config = (
        resolve_loss_config("ce", "eager")
        if position_weight == "dpace"
        else _DEFAULT_LOSS
    )
    results = []
    for diagnostics in (False, True):
        logits = values.clone().requires_grad_()
        confidence = confidence_values.clone().requires_grad_()
        loss, metrics = compute_metrics(
            logits,
            targets,
            confidence,
            mask,
            4,
            loss_config=loss_config,
            sample_from_anchor=sample_from_anchor,
            per_position_loss_weight=position_weight,
            base_logits=base if diagnostics else None,
        )
        loss.backward()
        results.append((loss.detach(), logits.grad, confidence.grad))
        if diagnostics:
            assert not metrics["base_loss_sum"].requires_grad
            assert not metrics["markov_loss_sum"].requires_grad
            torch.testing.assert_close(
                loss.detach(),
                metrics["markov_loss_sum"] + metrics["confidence_loss_sum"],
            )
    for actual, expected in zip(results[0], results[1], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert base.grad is None


@pytest.mark.parametrize(
    ("mask_values", "expected_correct", "expected_wrong", "expected_gain"),
    [([1, 1, 1, 1], 2, 1, 1), ([0, 1, 1, 0], 1, 1, 0)],
)
def test_markov_diagnostics_measure_improvements_and_harm(
    mask_values, expected_correct, expected_wrong, expected_gain
):
    base = _ids_to_logits(torch.tensor([[0, 1, 2, 3]]), 4)
    logits = _ids_to_logits(torch.tensor([[1, 2, 3, 3]]), 4)
    targets = _ids_to_logits(torch.tensor([[1, 1, 3, 3]]), 4)
    mask = torch.tensor([mask_values], dtype=torch.float32)
    loss, metrics = compute_metrics(
        logits, targets, None, mask, 4, loss_config=_DEFAULT_LOSS, base_logits=base
    )
    reference_base_loss, _ = compute_metrics(
        base, targets, None, mask, 4, loss_config=_DEFAULT_LOSS
    )
    torch.testing.assert_close(metrics["markov_loss_sum"], loss)
    torch.testing.assert_close(metrics["base_loss_sum"], reference_base_loss)
    assert metrics["markov_accept_rate_gain_sum"].item() == pytest.approx(expected_gain)
    assert metrics["markov_accept_len_gain_sum"].item() == pytest.approx(expected_gain)
    assert (
        metrics["markov_argmax_change_rate_sum"].item()
        == expected_correct + expected_wrong
    )
    assert metrics["markov_argmax_change_rate_total"].item() == mask.sum().item()
    torch.testing.assert_close(
        metrics["markov_logit_rms_sum"],
        ((logits - base).square().mean(-1).sqrt() * mask).sum(),
    )
    assert metrics["markov_head_change_correct_count_sum"].item() == expected_correct
    assert metrics["markov_head_change_wrong_count_sum"].item() == expected_wrong
    assert metrics["markov_head_harmed_count_sum"].item() == expected_wrong
    assert metrics["markov_head_change_accuracy_sum"].item() == expected_correct
    assert (
        metrics["markov_head_change_accuracy_total"].item()
        == expected_correct + expected_wrong
    )


def test_identical_base_and_markov_predictions_have_zero_diagnostic_gain():
    logits = _ids_to_logits(torch.tensor([[1, 0, 2, 3]]), 4)
    targets = _ids_to_logits(torch.tensor([[1, 1, 2, 0]]), 4)
    _, metrics = compute_metrics(
        logits,
        targets,
        None,
        torch.ones(1, 4),
        4,
        loss_config=_DEFAULT_LOSS,
        base_logits=logits,
    )
    torch.testing.assert_close(metrics["base_loss_sum"], metrics["markov_loss_sum"])
    for name in (
        "accept_rate_gain",
        "accept_len_gain",
        "logit_rms",
        "argmax_change_rate",
    ):
        assert metrics[f"markov_{name}_sum"].item() == pytest.approx(0.0, abs=1e-7)
    assert metrics["markov_head_change_correct_count_sum"].item() == 0
    assert metrics["markov_head_harmed_count_sum"].item() == 0


@pytest.mark.parametrize("with_markov", [False, True])
def test_confidence_bce_propagates_to_its_backbone_and_markov_features(with_markov):
    hidden = torch.zeros(1, 4, 3, requires_grad=True)
    sequential = torch.zeros(1, 4, 2, requires_grad=True) if with_markov else None
    features = DSparkDraftModel._confidence_features(hidden, sequential)
    head = ConfidenceHead(features.shape[-1])
    with torch.no_grad():
        head.proj.weight.fill_(1)
        head.proj.bias.zero_()
    logits = _ids_to_logits(torch.tensor([[0, 0, 0, 0]]), 2)
    targets = logits.clone()
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    loss, _ = compute_metrics(
        logits, targets, head(features), mask, 4, loss_config=_DEFAULT_LOSS
    )
    loss.backward()
    expected = -0.5 * torch.exp(-torch.arange(4, dtype=torch.float32) / 7) * mask[0] / 2
    torch.testing.assert_close(hidden.grad, expected.reshape(1, 4, 1).expand_as(hidden))
    if with_markov:
        torch.testing.assert_close(
            sequential.grad, expected.reshape(1, 4, 1).expand_as(sequential)
        )
