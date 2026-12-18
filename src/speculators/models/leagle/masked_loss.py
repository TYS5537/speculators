"""Opt-in output projection on supervised positions with full-step reductions."""

from functools import partial

import torch

from speculators.models.leagle.ascend_loss import try_vector_loss
from speculators.models.leagle.chunked_loss import (
    _project_chunk,
    _reduce_terms,
    main_head_gradients,
    predict_chunks,
    run_loss_chunk,
)
from speculators.models.sparse_teacher import select_teacher


def masked_training_step(objective, hidden, step, mask, rows):
    width = mask.shape[1]
    gradients = main_head_gradients(objective, hidden, step, mask)
    indices = mask[0].nonzero(as_tuple=True)[0]
    all_target_indices = indices + step if isinstance(rows, slice) else rows[indices]
    plans = (
        objective.teacher_cache.plan_chunks(
            indices.numel(),
            objective.chunk_size,
            indices=all_target_indices,
            supervised_only=True,
        )
        if objective.teacher_cache is not None
        else None
    )
    parts: list[list[torch.Tensor]] = [[] for _ in objective.loss_config]
    ids, labels, overlaps = [], [], []
    candidate_mask = objective.step_candidate_mask
    candidate_scale = objective.decay**step / candidate_mask.sum(
        dtype=torch.float32
    ).clamp_min(1)
    for start in range(0, indices.numel(), objective.chunk_size):
        selected = indices[start : start + objective.chunk_size]
        chunk = hidden[:, selected]
        plan = plans[start // objective.chunk_size] if plans is not None else None
        # SpecZip Top-K targets have no dense teacher lookup plan.
        result = (
            try_vector_loss(objective, chunk, plan, gradients)
            if plan is not None
            else None
        )
        if result is None:
            target_indices = all_target_indices[start : start + objective.chunk_size]
            function = partial(
                _project_chunk,
                loss_config=objective.loss_config,
                metrics=objective.collect_metrics,
                candidate=objective.candidate_loss is not None,
                teacher_cache=objective.teacher_cache,
                teacher_plan=plan,
                target_indices=target_indices,
                predict=objective.collect_metrics,
                shared_normalization=objective.shared_normalization,
            )
            arguments = (
                chunk,
                select_teacher(objective.targets, target_indices),
                objective.draft_weight,
                objective.teacher_weight,
                objective.down_weight,
            )
            result = run_loss_chunk(
                function, arguments, selected, gradients, objective.checkpoint_chunks
            )
        terms, predicted, targets, overlap, logits = result
        for destination, values in zip(parts, terms, strict=True):
            destination.append(values)
        if objective.collect_metrics:
            ids.append(predicted)
            labels.append(targets)
            overlaps.append(overlap)
        objective.add_candidate(
            chunk,
            logits,
            candidate_mask[:, selected],
            loss_scale=candidate_scale,
        )

    def aligned(values, dtype):
        full = torch.zeros((1, width), dtype=dtype, device=hidden.device)
        return full.index_copy(1, indices, torch.cat(values, dim=1)) if values else full

    if indices.numel():
        vectors = [[aligned(values, values[0].dtype)] for values in parts]
        loss = _reduce_terms(
            vectors, objective.loss_config, mask, step, objective.decay
        )
    else:
        # Keep zero gradients connected to the whole backbone and LM head. Empty
        # selections must not skip distributed backward or change optimizer state.
        loss = hidden[:, :1].sum() + objective.draft_weight[:1, :1].sum()
        if objective.down_weight is not None:
            loss = loss + objective.down_weight[:1, :1].sum()
        loss = loss.float() * 0.0
    if gradients is not None:
        loss = gradients.attach(loss)
    if objective.collect_metrics:
        objective.metrics.update_aligned(
            aligned(ids, torch.long),
            aligned(labels, torch.long),
            aligned(overlaps, torch.float32),
            step,
            valid=objective.step_metric_mask,
        )
    predictions = (
        predict_chunks(
            hidden, objective.draft_weight, objective.chunk_size, objective.down_weight
        )
        if objective.need_predictions
        else None
    )
    return predictions, loss
