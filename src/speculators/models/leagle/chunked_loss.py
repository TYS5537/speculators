"""Opt-in checkpointed vocabulary projection and per-position loss chunks.

Only the small loss/ID/overlap vectors survive between chunks. Backward recomputes
the vocabulary intermediates. The final masked reduction uses the original full
sequence denominator, decay and term order.
"""

from functools import partial

import torch
from torch.nn import functional
from torch.utils.checkpoint import checkpoint

from speculators import losses
from speculators.losses import eager
from speculators.losses.utils import exp_loss_decay, reduce_masked_loss
from speculators.models.eagle3.metrics import _distribution_overlap
from speculators.models.leagle.head_gradients import (
    FrozenHeadGradients,
    supports_fp32_head,
)
from speculators.models.leagle.latent_feedback import feedback_tokens
from speculators.models.leagle.output_head import project_output
from speculators.models.leagle.shared_loss import normalized_distribution, shared_terms
from speculators.models.leagle.teacher_cache import cached_terms
from speculators.models.leagle.training import TVOverlapProbe, trajectory_targets
from speculators.models.metrics import tv_loss_fused_or_eager


def validate_chunked_loss(loss_config):
    known = {
        "ce": (eager.ce_loss, losses.ce_loss),
        "tv": (eager.tv_loss, losses.tv_loss, tv_loss_fused_or_eager),
        "kl_div": (eager.kl_div_loss, losses.kl_div_loss),
    }
    if not loss_config or any(
        function not in known.get(name, ())
        for name, (function, _) in loss_config.items()
    ):
        raise ValueError(
            "LEAGLE chunked loss supports only built-in CE, TV and forward KL"
        )


def _project_chunk(
    hidden,
    teacher_hidden,
    weight,
    teacher_weight,
    down_weight=None,
    *,
    feedback_top_k=0,
    **options,
):
    logits = project_output(hidden, weight, down_weight)
    result = _chunk_terms(logits, teacher_hidden, teacher_weight, **options)
    if feedback_top_k:
        draft_ids = result[1]
        labels = (
            (draft_ids.unsqueeze(-1), None)
            if feedback_top_k == 1 and draft_ids is not None
            else feedback_tokens(logits, feedback_top_k)
        )
        return (*result, labels)
    return result


def _chunk_terms(
    logits,
    teacher_hidden,
    teacher_weight,
    *,
    loss_config,
    metrics,
    candidate,
    teacher_cache=None,
    teacher_plan=None,
    target_start=0,
    target_indices=None,
    predict=True,
    shared_normalization=False,
):
    if shared_normalization:
        if teacher_cache is not None:
            probabilities, target_ids = teacher_cache.get(
                teacher_hidden,
                teacher_weight,
                start=target_start,
                indices=target_indices,
                plan=teacher_plan,
            )
        else:
            with torch.no_grad():
                targets = functional.linear(teacher_hidden, teacher_weight)
                probabilities = normalized_distribution(targets)[1]
                target_ids = targets.argmax(-1)
        terms, overlap, teacher = shared_terms(
            logits, probabilities, target_ids, loss_config, metrics, candidate
        )
        draft_ids = teacher.ids if teacher is not None else None
        if predict and draft_ids is None:
            draft_ids = logits.argmax(-1)
        return (
            terms,
            draft_ids if predict else None,
            target_ids if metrics else None,
            overlap,
            teacher,
        )
    if teacher_cache is not None:
        probabilities, target_ids = teacher_cache.get(
            teacher_hidden,
            teacher_weight,
            start=target_start,
            indices=target_indices,
            plan=teacher_plan,
        )
        terms, overlap = cached_terms(
            logits, probabilities, target_ids, loss_config, metrics
        )
        return (
            terms,
            logits.argmax(-1) if predict else None,
            target_ids if metrics else None,
            overlap,
            logits.detach() if candidate else None,
        )
    with torch.no_grad():
        targets = functional.linear(teacher_hidden, teacher_weight)
    probe = TVOverlapProbe(loss_config) if metrics else None
    config = probe.loss_config if probe is not None else loss_config
    terms = tuple(function(logits, targets) for function, _ in config.values())
    target_ids = targets.argmax(-1) if metrics else None
    overlap = None
    if metrics:
        overlap = probe.overlap
        if overlap is None:
            overlap = _distribution_overlap(logits, targets)
    return (
        terms,
        logits.argmax(-1) if predict else None,
        target_ids,
        overlap,
        logits.detach() if candidate else None,
    )


def _reduce_terms(parts, loss_config, mask, step, decay):
    total = torch.zeros((), dtype=torch.float32, device=mask.device)
    positions = torch.full(mask.shape, step, dtype=torch.long, device=mask.device)
    for vectors, (_, weight) in zip(parts, loss_config.values(), strict=True):
        vector = vectors[0] if len(vectors) == 1 else torch.cat(vectors, dim=1)
        mean = reduce_masked_loss(
            vector, mask, positions, partial(exp_loss_decay, gamma=decay)
        )
        total = total + weight * mean
    return total


@torch.no_grad()
def predict_chunks(hidden, weight, chunk_size, down_weight=None):
    return torch.cat(
        [
            project_output(
                hidden[:, start : start + chunk_size], weight, down_weight
            ).argmax(-1)
            for start in range(0, hidden.shape[1], chunk_size)
        ],
        dim=1,
    )


def _project_latent_chunk(hidden, teacher, indices, *weights, **options):
    # Gather inside the checkpoint to avoid retaining repeated teacher states.
    return _project_chunk(hidden, teacher[:, indices], *weights, **options)


def chunked_latent_rollout(objective, states):
    """Project anchor-major horizon rows in bounded chunks, then reduce by step.

    Only per-row loss/diagnostic vectors outlive a chunk. The original packed
    indices identify teacher targets even when the anchors have been sampled.
    """
    steps = len(states)
    width, device = states[0].shape[1], states[0].device
    hidden = torch.stack(states, dim=2).flatten(1, 2)
    anchors = objective.anchor_indices
    if anchors is None:
        anchors = torch.arange(width, device=device)
    teacher_rows = (
        (anchors[:, None] + torch.arange(steps, device=device))
        .clamp(max=objective.docs.shape[1] - 1)
        .flatten()
    )

    feedback = objective.feedback
    feedback_active = feedback is not None and feedback.active(0)
    project = partial(
        _project_latent_chunk,
        loss_config=objective.loss_config,
        metrics=objective.collect_metrics,
        candidate=False,
        predict=objective.need_predictions or objective.collect_metrics,
        shared_normalization=objective.shared_normalization,
        feedback_top_k=feedback.top_k if feedback_active else 0,
    )
    chunks = []
    for start in range(0, hidden.shape[1], objective.chunk_size):
        rows = slice(start, start + objective.chunk_size)
        args = (
            hidden[:, rows],
            objective.targets,
            teacher_rows[rows],
            objective.draft_weight,
            objective.teacher_weight,
            objective.down_weight,
        )
        result = (
            checkpoint(project, *args, use_reentrant=False, preserve_rng_state=True)
            if torch.is_grad_enabled()
            else project(*args)
        )
        if feedback_active:
            ids, probabilities = result[-1]
            for step in range(steps - 1):
                offset = (step - start) % steps
                if offset >= ids.shape[1]:
                    continue
                labels = slice(offset, None, steps)
                anchor = (start + offset) // steps
                selected_ids = ids[:, labels]
                feedback.consume(
                    step,
                    slice(anchor, anchor + selected_ids.shape[1]),
                    (
                        selected_ids,
                        None if probabilities is None else probabilities[:, labels],
                    ),
                )
            result = result[:-1]
        chunks.append(result)

    def unpack(vectors):
        return torch.cat(vectors, dim=1).reshape(1, width, steps)

    terms = [
        unpack([result[0][i] for result in chunks])
        for i in range(len(objective.loss_config))
    ]
    predictions = (
        unpack([result[1] for result in chunks])
        if objective.need_predictions or objective.collect_metrics
        else None
    )
    if objective.collect_metrics:
        target_ids = unpack([result[2] for result in chunks])
        overlaps = unpack([result[3] for result in chunks])
    for step in range(min(steps, objective.docs.shape[1])):
        _, mask = trajectory_targets(
            objective.docs, objective.valid, objective.anchor_indices, step
        )
        aligned = slice(0, mask.shape[1])
        objective.loss = objective.loss + _reduce_terms(
            [[term[:, aligned, step]] for term in terms],
            objective.loss_config,
            mask,
            step,
            objective.decay,
        )
        if objective.collect_metrics:
            objective.metrics.update_aligned(
                predictions[:, aligned, step],
                target_ids[:, aligned, step],
                overlaps[:, aligned, step],
                step,
                valid=objective.valid_starts[:, aligned] & mask,
            )
    return predictions.unbind(-1) if objective.need_predictions else ()


def chunked_training_step(objective, hidden, step, mask, rows):
    width = mask.shape[1]
    indices = None if isinstance(rows, slice) else rows
    plans = (
        objective.teacher_cache.plan_chunks(
            width, objective.chunk_size, start=step, indices=indices
        )
        if objective.teacher_cache is not None
        else None
    )
    gradients = main_head_gradients(objective, hidden, step, mask)
    parts = [[] for _ in objective.loss_config]
    predictions, target_ids, overlaps = [], [], []
    candidate_mask = objective.step_candidate_mask
    candidate_scale = objective.decay**step / candidate_mask.sum(
        dtype=torch.float32
    ).clamp_min(1)
    feedback = objective.feedback
    feedback_active = feedback is not None and feedback.active(step)
    function = partial(
        _project_chunk,
        loss_config=objective.loss_config,
        metrics=objective.collect_metrics,
        candidate=objective.candidate_loss is not None,
        predict=objective.need_predictions or objective.collect_metrics,
        shared_normalization=objective.shared_normalization,
        feedback_top_k=feedback.top_k if feedback_active else 0,
    )
    for start in range(0, width, objective.chunk_size):
        end = min(start + objective.chunk_size, width)
        target_indices = indices[start:end] if indices is not None else None
        teacher_rows = (
            slice(start + step, end + step)
            if target_indices is None
            else target_indices
        )
        project = (
            partial(
                function,
                teacher_cache=objective.teacher_cache,
                target_start=start + step,
                target_indices=target_indices,
                teacher_plan=plans[start // objective.chunk_size]
                if plans is not None
                else None,
            )
            if objective.teacher_cache is not None
            else function
        )
        arguments = (
            hidden[:, start:end],
            objective.targets[:, teacher_rows],
            objective.draft_weight,
            objective.teacher_weight,
            objective.down_weight,
        )
        result = (
            gradients.project(project, arguments, slice(start, end))
            if gradients is not None
            else checkpoint(
                project, *arguments, use_reentrant=False, preserve_rng_state=True
            )
            if torch.is_grad_enabled()
            else project(*arguments)
        )
        terms, ids, labels, overlap, logits = result[:5]
        if feedback_active:
            feedback.consume(step, slice(start, end), result[-1])
        for destination, values in zip(parts, terms, strict=True):
            destination.append(values)
        if ids is not None:
            predictions.append(ids)
        if objective.collect_metrics:
            target_ids.append(labels)
            overlaps.append(overlap)
        if objective.candidate_loss is not None:
            # Use the full step's denominator for every chunk, never a per-chunk mean.
            objective.add_candidate(
                hidden[:, start:end],
                logits,
                candidate_mask[:, start:end],
                loss_scale=candidate_scale,
            )
    if objective.collect_metrics:
        objective.metrics.update_aligned(
            torch.cat(predictions, dim=1),
            torch.cat(target_ids, dim=1),
            torch.cat(overlaps, dim=1),
            step,
            valid=objective.step_metric_mask,
        )
    if width < hidden.shape[1] and objective.need_predictions:
        predictions.append(
            predict_chunks(
                hidden[:, width:],
                objective.draft_weight,
                objective.chunk_size,
                objective.down_weight,
            )
        )
    loss = _reduce_terms(parts, objective.loss_config, mask, step, objective.decay)
    if gradients is not None:
        loss = gradients.attach(loss)
    return (
        torch.cat(predictions, dim=1) if objective.need_predictions else None,
        loss,
    )


def main_head_gradients(objective, hidden, step, mask):
    return (
        FrozenHeadGradients(hidden, objective.loss_config, mask, step, objective.decay)
        if objective.stream_main_loss
        and torch.is_grad_enabled()
        and supports_fp32_head(hidden)
        else None
    )
