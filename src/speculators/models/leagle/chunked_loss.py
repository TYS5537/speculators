"""Chunked vocabulary projection and per-position training losses.

By default, backward recomputes vocabulary intermediates to save memory. The
final masked reduction uses the original full sequence denominator, decay and
term order for either activation policy.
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
from speculators.models.leagle.output_head import project_output
from speculators.models.leagle.shared_loss import normalized_distribution, shared_terms
from speculators.models.leagle.teacher_cache import cached_terms
from speculators.models.leagle.training import TVOverlapProbe
from speculators.models.metrics import tv_loss_fused_or_eager
from speculators.models.sparse_teacher import SparseTeacher, select_teacher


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
    logits = project_output(hidden, weight, down_weight)
    if isinstance(teacher_hidden, SparseTeacher):
        result = teacher_hidden.evaluate(logits, loss_config)
        terms = {"ce": result.ce, "tv": 1 - result.overlap}
        return (
            tuple(terms[name] for name in loss_config),
            logits.argmax(-1) if predict else None,
            result.ids if metrics else None,
            result.overlap.detach() if metrics else None,
            logits.detach() if candidate else None,
        )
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


def run_loss_chunk(project, arguments, rows, gradients, checkpoint_chunks):
    if gradients is not None:
        return gradients.project(project, arguments, rows)
    if checkpoint_chunks and torch.is_grad_enabled():
        return checkpoint(
            project, *arguments, use_reentrant=False, preserve_rng_state=True
        )
    return project(*arguments)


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
    function = partial(
        _project_chunk,
        loss_config=objective.loss_config,
        metrics=objective.collect_metrics,
        candidate=objective.candidate_loss is not None,
        predict=objective.need_predictions or objective.collect_metrics,
        shared_normalization=objective.shared_normalization,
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
            select_teacher(objective.targets, teacher_rows),
            objective.draft_weight,
            objective.teacher_weight,
            objective.down_weight,
        )
        terms, ids, labels, overlap, logits = run_loss_chunk(
            project,
            arguments,
            slice(start, end),
            gradients,
            objective.checkpoint_chunks,
        )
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
