"""Loss and metrics for the DSpark draft model.

loss = compound_loss(logits, targets) + conf_alpha * BCE(confidence, accept_rate)

Confidence BCE follows the draft position weights. Its detached target is the
analytical acceptance rate: the probability overlap between draft and verifier.
Optional base-logit diagnostics measure the effect of the Markov head.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn.functional import (
    binary_cross_entropy_with_logits,
    softmax,
)

from speculators.losses.utils import reduce_masked_loss
from speculators.models.metrics import (
    LossConfig,
    compound_loss,
    compute_accepted_length_counts,
    compute_accuracy_multi_step,
    dflash_loss_decay,
    dpace_loss_decay,
    select_metric_schema,
)

__all__ = [
    "TokenOutputs",
    "compute_metrics",
    "compute_token_outputs",
    "select_logged_metrics",
]

_EPS = 1e-8
_CORE_LOGGED_METRICS = frozenset(
    {
        "loss",
        "full_acc",
        "accept_len",
        "eal",
        "confidence_loss",
    }
)


def select_logged_metrics(
    metrics: dict[str, torch.Tensor],
    *,
    include_diagnostics: bool = False,
) -> dict[str, torch.Tensor]:
    """Keep the compact DSpark train/validation logging schema."""
    return select_metric_schema(
        metrics, _CORE_LOGGED_METRICS, include_diagnostics=include_diagnostics
    )


def _masked_weighted_mean(
    elementwise: torch.Tensor,  # [1, T]
    loss_mask: torch.Tensor,  # [1, T]
    weights: torch.Tensor | None = None,  # [1, T]
) -> torch.Tensor:
    """Masked mean; optional weights scale the numerator only (same as draft decay)."""
    loss_mask = loss_mask.to(elementwise.dtype)
    weighted = elementwise * loss_mask
    if weights is not None:
        weighted = weighted * weights.to(elementwise.dtype)
    return (weighted.sum(dim=1) / (loss_mask.sum(dim=1) + _EPS)).mean()


def _change_outcome_metrics(
    prefix: str,
    candidate_ids: torch.Tensor,
    base_ids: torch.Tensor,
    target_ids: torch.Tensor,
    loss_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Count whether changed argmax predictions became correct or wrong."""
    valid = loss_mask.bool()
    changed = (candidate_ids != base_ids) & valid
    candidate_correct = candidate_ids == target_ids
    base_correct = base_ids == target_ids

    changed_to_correct = changed & candidate_correct
    changed_to_wrong = changed & ~candidate_correct
    harmed = changed & base_correct & ~candidate_correct
    dtype = torch.float32
    correct_count = changed_to_correct.sum().to(dtype)
    wrong_count = changed_to_wrong.sum().to(dtype)
    harmed_count = harmed.sum().to(dtype)
    changed_count = changed.sum().to(dtype)
    one = torch.ones((), device=loss_mask.device, dtype=dtype)

    return {
        f"{prefix}_change_correct_count_sum": correct_count,
        f"{prefix}_change_correct_count_total": one,
        f"{prefix}_change_wrong_count_sum": wrong_count,
        f"{prefix}_change_wrong_count_total": one.clone(),
        f"{prefix}_harmed_count_sum": harmed_count,
        f"{prefix}_harmed_count_total": one.clone(),
        f"{prefix}_change_accuracy_sum": correct_count.clone(),
        f"{prefix}_change_accuracy_total": changed_count,
    }


@dataclass
class TokenOutputs:
    """Small per-token outputs retained after checkpointed vocabulary projection."""

    losses: dict[str, torch.Tensor]
    accept_rate: torch.Tensor
    pred_ids: torch.Tensor
    target_ids: torch.Tensor
    logits_dtype: torch.dtype


def compute_token_outputs(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_config: LossConfig,
    *,
    tv_loss_fn: Callable | None = None,
    target_log_normalizer: torch.Tensor | None = None,
    target_argmax_ids: torch.Tensor | None = None,
) -> TokenOutputs:
    """Evaluate unchanged loss functions before reducing across complete blocks.

    Call inside the head checkpoint so neither logits nor FP32 probability
    tensors survive the forward pass. Pruned-vocabulary KD remains conditional;
    acceptance and confidence use the verifier's full distribution.
    """
    if (target_log_normalizer is None) != (target_argmax_ids is None):
        raise ValueError(
            "Full target normalizer and argmax IDs must be provided together"
        )
    if target_log_normalizer is not None and (
        target_log_normalizer.shape != targets.shape[:-1]
        or target_argmax_ids.shape != targets.shape[:-1]
    ):
        raise ValueError("Full target statistics must align with target positions")
    # Put differentiable work first: checkpoint early-stop can skip diagnostics
    # during backward recomputation once all saved loss tensors are rebuilt.
    losses = {name: fn(logits, targets) for name, (fn, _) in loss_config.items()}
    with torch.no_grad():
        target_ids = (
            targets.argmax(dim=-1) if target_argmax_ids is None else target_argmax_ids
        )
        pred_ids = logits.argmax(dim=-1)
        if tv_loss_fn is not None and target_log_normalizer is None:
            accept_rate = (1.0 - tv_loss_fn(logits, targets)).clamp(0.0, 1.0)
        else:
            target_p = (
                softmax(targets.float(), dim=-1)
                if target_log_normalizer is None
                else torch.exp(
                    targets.float() - target_log_normalizer.float().unsqueeze(-1)
                )
            )
            draft_p = softmax(logits.float(), dim=-1)
            accept_rate = torch.minimum(draft_p, target_p).sum(dim=-1)
            del draft_p, target_p
    return TokenOutputs(losses, accept_rate, pred_ids, target_ids, logits.dtype)


def compute_metrics(  # noqa: C901
    logits: torch.Tensor | None,  # [1, T, draft_vocab_size]
    targets: torch.Tensor | None,  # [1, T, draft_vocab_size]
    confidence_logits: torch.Tensor | None,  # [1, T] or None
    loss_mask: torch.Tensor,  # [1, T]
    block_size: int,
    loss_config: LossConfig,
    gamma: float = 7.0,
    confidence_head_alpha: float = 1.0,
    base_logits: torch.Tensor | None = None,
    per_position_loss_weight: str = "fixed-exp-decay",
    dpace_alpha: float = 0.5,
    sample_from_anchor: bool = True,
    *,
    tv_loss_fn: Callable | None = None,
    target_log_normalizer: torch.Tensor | None = None,
    target_argmax_ids: torch.Tensor | None = None,
    confidence_diagnostics: bool = True,
    token_outputs: TokenOutputs | None = None,
) -> tuple[torch.Tensor, dict]:
    """Compute the DSpark loss and a metrics dict (``*_sum``/``*_total`` pairs)."""

    if token_outputs is None:
        if logits is None or targets is None:
            raise ValueError("Dense metrics require logits and targets")
        device, seq_len, logits_dtype = logits.device, logits.shape[1], logits.dtype
    else:
        if logits is not None or targets is not None or base_logits is not None:
            raise ValueError("Precomputed token outputs cannot use dense logits")
        if set(token_outputs.losses) != set(loss_config):
            raise ValueError("Precomputed losses must match the loss configuration")
        device, seq_len = loss_mask.device, loss_mask.shape[1]
        logits_dtype = token_outputs.logits_dtype
    pos_idx = (torch.arange(seq_len, device=device) % block_size).unsqueeze(0)
    start_pos = 0 if sample_from_anchor else 1
    if token_outputs is not None:
        accept_rate = token_outputs.accept_rate
        pred_ids = token_outputs.pred_ids
        target_ids = token_outputs.target_ids
    else:
        if (target_log_normalizer is None) != (target_argmax_ids is None):
            raise ValueError(
                "Full target normalizer and argmax IDs must be provided together"
            )
        if (
            target_log_normalizer is not None
            and target_argmax_ids is not None
            and (
                target_log_normalizer.shape != targets.shape[:-1]
                or target_argmax_ids.shape != targets.shape[:-1]
            )
        ):
            raise ValueError("Full target statistics must align with target positions")
        # Analytical overlap is the target for confidence and acceptance metrics.
        with torch.no_grad():
            target_p = (
                softmax(targets.float(), dim=-1)
                if target_log_normalizer is None
                else torch.exp(
                    targets.float() - target_log_normalizer.float().unsqueeze(-1)
                )
            )
            target_ids = (
                torch.argmax(targets, dim=-1)
                if target_argmax_ids is None
                else target_argmax_ids
            )
            draft_p = softmax(logits.float(), dim=-1)
            accept_rate = (
                (1.0 - tv_loss_fn(logits, targets)).clamp(0.0, 1.0)
                if tv_loss_fn is not None and target_log_normalizer is None
                else torch.minimum(draft_p, target_p).sum(dim=-1)
            )
            pred_ids = torch.argmax(logits, dim=-1)
            del draft_p
            # Only optional base diagnostics need these full-vocabulary probabilities
            # after this point. Do not retain them while building the loss graph.
            if base_logits is None:
                del target_p

    confidence_dpace_weights = None
    if per_position_loss_weight == "dpace":
        # The training CLI restricts D-PACE to a single CE loss. Reuse that
        # loss's detached weights for confidence instead of recomputing CE over
        # the vocabulary. Later base-diagnostic calls must not replace them.
        def decay_fn(pos, *, elementwise_loss, **_kwargs):
            nonlocal confidence_dpace_weights
            weights = dpace_loss_decay(
                pos,
                loss_mask=loss_mask,
                block_size=block_size,
                dpace_alpha=dpace_alpha,
                elementwise_loss=elementwise_loss,
            )
            if confidence_dpace_weights is None:
                confidence_dpace_weights = weights
            return weights

        draft_weights = None
    else:
        draft_weights = dflash_loss_decay(
            pos_idx.to(logits_dtype),
            gamma=gamma,
            sample_from_anchor=sample_from_anchor,
        )
        decay_fn = lambda _pos, **_kw: draft_weights  # noqa: E731

    if token_outputs is None:
        final_draft_loss, term_losses = compound_loss(
            logits,
            targets,
            loss_mask,
            pos_idx,
            loss_config=loss_config,
            decay_fn=decay_fn,
        )
    else:
        final_draft_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
        term_losses = {}
        for name, (_, weight) in loss_config.items():
            term = reduce_masked_loss(
                token_outputs.losses[name], loss_mask, pos_idx, decay_fn
            )
            if len(loss_config) > 1:
                term_losses[f"{name}_loss"] = term.detach()
            final_draft_loss = final_draft_loss + weight * term
    loss = final_draft_loss
    base_loss = None
    if base_logits is not None:
        with torch.no_grad():
            base_loss, _ = compound_loss(
                base_logits.detach(),
                targets,
                loss_mask,
                pos_idx,
                loss_config=loss_config,
                decay_fn=decay_fn,
            )

    num_blocks = seq_len // block_size
    with torch.no_grad():
        accept_blocks = accept_rate.view(num_blocks, block_size)
        draft_mask = loss_mask.to(accept_rate.dtype).view(num_blocks, block_size)[
            :, start_pos:
        ]
        accept_prefix = (accept_blocks[:, start_pos:] * draft_mask).cumprod(dim=-1)

    metrics: dict[str, Any] = {}
    metrics["supervision_total"] = loss_mask.float().sum().detach()
    if base_loss is not None:
        metrics["base_loss_sum"] = base_loss.detach().clone()
        metrics["base_loss_total"] = torch.ones((), device=device)
        metrics["markov_loss_sum"] = final_draft_loss.detach().clone()
        metrics["markov_loss_total"] = torch.ones((), device=device)
    if confidence_logits is not None:
        c_star = accept_rate.detach().to(confidence_logits.dtype)
        bce = binary_cross_entropy_with_logits(
            confidence_logits, c_star, reduction="none"
        )
        conf_weights = (
            confidence_dpace_weights
            if per_position_loss_weight == "dpace"
            else draft_weights
        )
        conf_loss = _masked_weighted_mean(bce, loss_mask, conf_weights)
        loss = loss + confidence_head_alpha * conf_loss

        if confidence_diagnostics:
            conf_prob = confidence_logits.float().sigmoid()
        with torch.no_grad():
            metrics["confidence_loss_sum"] = conf_loss.detach().clone()
            metrics["confidence_loss_total"] = torch.ones((), device=device)
            if confidence_diagnostics:
                mask_f = loss_mask.to(accept_rate.dtype)
                mask_total = mask_f.sum().clamp_min(1.0)
                metrics["confidence_abs_error_sum"] = (
                    (conf_prob - accept_rate).abs() * mask_f
                ).sum()
                metrics["confidence_abs_error_total"] = mask_total
                metrics["confidence_pred_mean_sum"] = (conf_prob * mask_f).sum()
                metrics["confidence_pred_mean_total"] = mask_total.clone()
                conf_prefix = (
                    conf_prob.view(num_blocks, block_size)[:, start_pos:] * draft_mask
                ).cumprod(dim=-1)
                metrics["confidence_cumprod_bias_sum"] = (
                    (conf_prefix - accept_prefix) * draft_mask
                ).sum()
                metrics["confidence_cumprod_bias_total"] = draft_mask.sum().clamp_min(
                    1.0
                )

    ones = torch.ones((), device=device)
    metrics["loss_sum"] = loss.detach().clone()
    metrics["loss_total"] = ones
    for term_name, term_val in term_losses.items():
        metrics[f"{term_name}_sum"] = term_val
        metrics[f"{term_name}_total"] = ones.clone()

    with torch.no_grad():
        mask_f = loss_mask.to(accept_rate.dtype)
        metrics["accept_rate_sum"] = (accept_rate * mask_f).sum()
        metrics["accept_rate_total"] = mask_f.sum().clamp_min(1.0)
        per_block_len = accept_prefix.sum(dim=-1) + 1.0
        block_valid = (draft_mask.sum(dim=-1) > 0).to(accept_rate.dtype)
        metrics["accept_len_sum"] = (per_block_len * block_valid).sum()
        metrics["accept_len_total"] = block_valid.sum().clamp_min(1.0)

        if base_logits is not None:
            base_p = softmax(base_logits.float(), dim=-1)
            base_accept_rate = torch.minimum(base_p, target_p).sum(dim=-1)
            del base_p, target_p
            base_accept_blocks = base_accept_rate.view(num_blocks, block_size)
            base_prefix = (base_accept_blocks[:, start_pos:] * draft_mask).cumprod(
                dim=-1
            )
            base_per_block_len = base_prefix.sum(dim=-1) + 1.0
            metrics["base_accept_rate_sum"] = (base_accept_rate * mask_f).sum()
            metrics["base_accept_rate_total"] = mask_f.sum().clamp_min(1.0)
            metrics["markov_accept_rate_gain_sum"] = (
                (accept_rate - base_accept_rate) * mask_f
            ).sum()
            metrics["markov_accept_rate_gain_total"] = mask_f.sum().clamp_min(1.0)
            metrics["base_accept_len_sum"] = (base_per_block_len * block_valid).sum()
            metrics["base_accept_len_total"] = block_valid.sum().clamp_min(1.0)
            metrics["markov_accept_len_gain_sum"] = (
                (per_block_len - base_per_block_len) * block_valid
            ).sum()
            metrics["markov_accept_len_gain_total"] = block_valid.sum().clamp_min(1.0)

            delta_logits = logits.float() - base_logits.float()
            delta_rms = delta_logits.square().mean(dim=-1).sqrt()
            metrics["markov_logit_rms_sum"] = (delta_rms * mask_f).sum()
            metrics["markov_logit_rms_total"] = mask_f.sum().clamp_min(1.0)
            argmax_changed = (logits.argmax(dim=-1) != base_logits.argmax(dim=-1)).to(
                mask_f.dtype
            )
            metrics["markov_argmax_change_rate_sum"] = (argmax_changed * mask_f).sum()
            metrics["markov_argmax_change_rate_total"] = mask_f.sum().clamp_min(1.0)
            base_ids = base_logits.argmax(dim=-1)
            metrics.update(
                _change_outcome_metrics(
                    "markov_head",
                    logits.argmax(dim=-1),
                    base_ids,
                    target_ids,
                    loss_mask,
                )
            )

    correct_per_pos, total_per_pos = compute_accuracy_multi_step(
        pred_ids, target_ids, loss_mask, pos_idx, block_size
    )
    metrics["eal_sum"], metrics["eal_total"] = compute_accepted_length_counts(
        (pred_ids == target_ids).reshape(-1, block_size)[:, start_pos:],
        loss_mask.bool().reshape(-1, block_size)[:, start_pos:],
    )
    metrics["full_acc_sum"] = correct_per_pos[start_pos:].sum()
    metrics["full_acc_total"] = total_per_pos[start_pos:].sum()
    for pos in range(start_pos, block_size):
        metrics[f"position_{pos}_acc_sum"] = correct_per_pos[pos]
        metrics[f"position_{pos}_acc_total"] = total_per_pos[pos]

    return loss, metrics
