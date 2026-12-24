"""Supervision, candidate distillation and metrics for one LEAGLE forward."""

from functools import partial

import torch

from speculators.losses import compound_loss, exp_loss_decay, kl_div_loss
from speculators.models.eagle3.metrics import (
    EagleTrainingMetrics,
    _distribution_overlap,
)
from speculators.models.leagle.chunked_loss import (
    chunked_training_step,
    predict_chunks,
    validate_chunked_loss,
)
from speculators.models.leagle.head_gradients import supports_fp32_head
from speculators.models.leagle.loop_hidden_loss import LoopHiddenAlignment
from speculators.models.leagle.masked_loss import masked_training_step
from speculators.models.leagle.output_head import (
    cast_frozen_weight,
    training_output_weights,
)
from speculators.models.leagle.shared_loss import CandidateTeacher
from speculators.models.leagle.teacher_cache import TeacherCache, validate_teacher_cache
from speculators.models.leagle.training import TVOverlapProbe, trajectory_targets
from speculators.models.sparse_teacher import SparseTeacher


def select_candidate_positions(mask, stride, step):
    """Select every Nth eligible position, rotating the phase across TTT steps.

    Count eligible positions rather than padding/prompt positions. Short nonempty
    steps retain at least one sample; no RNG state is consumed or checkpointed.
    This is a deterministic subsampled objective, not full-KL equivalence.
    """
    if stride == 1:
        return mask
    ordinal = mask.long().cumsum(-1) - 1
    phase = step % mask.sum(-1, keepdim=True).clamp(min=1, max=stride)
    return mask & (ordinal.remainder(stride) == phase)


class TrainingObjective:
    def __init__(
        self,
        model,
        teacher_hidden,
        docs,
        mask,
        steps,
        decay,
        loss_config,
        collect,
        chunk_size,
        initial_loss,
        *,
        grad_addmm=False,
        candidate_backward_recompute=False,
        teacher_cache_mb=0,
        cache_frozen_head_weights=False,
        cache_teacher_indices=False,
        masked_head=False,
        need_predictions=True,
        cache_supervised=False,
        shared_normalization=False,
        stream_main_loss=False,
        checkpoint_chunks=True,
        candidate_train_stride=1,
        loop_hs_loss=False,
        loop_hs_loss_weight=0.1,
        anchor_indices=None,
    ):
        self.model, self.docs, self.decay = model, docs, decay
        self.anchor_indices = anchor_indices
        independent = model.config.independent_decoders
        self.active_step = (
            steps - 1 if independent and not model.leagle_joint_training else None
        )
        self.supervision_total = (
            initial_loss.new_zeros((), dtype=torch.float32) if independent else None
        )
        # Each row holds a detached step loss and whether it had supervision.
        # Preallocate every step so short sequences emit identical keys on all ranks.
        self.position_losses = (
            initial_loss.new_zeros((steps, 2), dtype=torch.float32)
            if independent and collect
            else None
        )
        self.first_projected_step = (
            self.active_step
            if self.active_step is not None and not (collect or need_predictions)
            else 0
        )
        sparse = isinstance(teacher_hidden, SparseTeacher)
        # Combining CE/TV adjoints before a low-precision cast changes gradients.
        # Keep native loss kernels in BF16/FP16, including FP32-input autocast.
        self.shared_normalization = (
            not sparse and shared_normalization and supports_fp32_head(teacher_hidden)
        )
        self.stream_main_loss = stream_main_loss
        self.checkpoint_chunks = checkpoint_chunks
        self.candidate_backward_recompute = candidate_backward_recompute
        self.candidate_train_stride = candidate_train_stride
        self.masked_head, self.need_predictions = masked_head, need_predictions
        self.collect_metrics, self.chunk_size = collect, chunk_size
        self.cache_frozen_weights = cache_frozen_head_weights and bool(chunk_size)
        self.draft_weight, self.teacher_weight = training_output_weights(
            model,
            cache_autocast=self.cache_frozen_weights,
            step=self.first_projected_step,
        )
        self.down_weight = (
            model.head_for_step(self.first_projected_step).down_proj.weight
            if model.low_rank_main
            else None
        )
        self.loss_config = (
            {"kl_div": (kl_div_loss, 1.0)} if loss_config is None else loss_config
        )
        self.loss = initial_loss
        self.candidate_loss = (
            model.candidate_head.loss_accumulator(
                grad_addmm=grad_addmm,
                valid_only=masked_head or candidate_train_stride > 1,
                backward_recompute=candidate_backward_recompute,
            )
            if model.candidate_head is not None and not model.low_rank_main
            else None
        )
        self.candidate_counts = {
            name: initial_loss.float().clone() for name in ("kl", "recall", "total")
        }
        self.valid = docs >= 0
        if mask is not None:
            self.valid = self.valid & mask.bool()
        starts = slice(None) if anchor_indices is None else anchor_indices
        self.valid_starts = self.valid[:, starts]
        self.metrics = (
            EagleTrainingMetrics(docs[:, starts], self.valid_starts, steps)
            if collect
            else None
        )
        if chunk_size:
            validate_chunked_loss(self.loss_config)
        if not sparse and (shared_normalization or stream_main_loss):
            validate_teacher_cache(self.loss_config, teacher_hidden.device)
        if stream_main_loss and (
            model.config.independent_heads
            or self.draft_weight.requires_grad
            or model.verifier_lm_head.weight.requires_grad
        ):
            raise ValueError("Streaming main loss requires frozen output matrices")
        self.loop_hs_weight = loop_hs_loss_weight
        self.loop_hs = None
        self.compact_target_indices = None
        self.teacher_cache = None
        if sparse:
            # Probabilities are already cached. Project only the draft chunks.
            self._set_sparse_targets(teacher_hidden, loop_hs_loss)
            return
        self._set_dense_targets(
            teacher_hidden,
            steps,
            loop_hs_loss,
            teacher_cache_mb,
            cache_supervised,
            cache_teacher_indices,
        )

    def _set_sparse_targets(self, teacher, loop_hs_loss):
        if loop_hs_loss:
            raise ValueError("LEAGLE loop HS alignment requires a dense teacher")
        if self.draft_weight.shape[0] != teacher.vocab_size:
            raise ValueError("Top-K teachers require the full draft vocabulary")
        if not set(self.loss_config) <= {"ce", "tv"}:
            raise ValueError("Top-K teachers support only CE and TV losses")
        self.targets = teacher

    def _set_dense_targets(
        self,
        teacher_hidden,
        steps,
        loop_hs_loss,
        teacher_cache_mb,
        cache_supervised,
        cache_teacher_indices,
    ):
        model, docs = self.model, self.docs
        anchor_indices, chunk_size = self.anchor_indices, self.chunk_size
        cache_mask = self.valid
        with torch.no_grad():
            self.targets = model.verifier_norm(teacher_hidden)
            if loop_hs_loss and self.loop_hs_weight > 0 and model.config.num_loops > 1:
                self.loop_hs = LoopHiddenAlignment(
                    model, self.targets, docs, self.valid, self.decay, anchor_indices
                )
            if anchor_indices is not None and (not chunk_size or teacher_cache_mb):
                # Dense and cached projections only visit the union of sampled spans.
                offsets = torch.arange(min(steps, docs.shape[1]), device=docs.device)[
                    self.first_projected_step :
                ]
                rows = (anchor_indices + offsets[:, None]).clamp(max=docs.shape[1] - 1)
                unique, self.compact_target_indices = rows.unique(return_inverse=True)
                self.targets = self.targets[:, unique]
                cache_mask = self.valid[:, unique]
            if not chunk_size:
                self.targets = model.verifier_lm_head(self.targets)
        if teacher_cache_mb:
            validate_teacher_cache(self.loss_config, teacher_hidden.device)
            self.teacher_cache = TeacherCache(
                self.targets,
                self.teacher_weight,
                budget_bytes=teacher_cache_mb * 1024 * 1024,
                chunk_size=chunk_size,
                priority_mask=cache_mask if cache_supervised else None,
                shared_normalization=self.shared_normalization,
                cache_indices=cache_teacher_indices,
            )
        self.target_ids = (
            self.targets.argmax(-1) if self.collect_metrics and not chunk_size else None
        )
        self.probe = (
            TVOverlapProbe(self.loss_config)
            if self.collect_metrics and not chunk_size
            else None
        )
        if self.probe is not None:
            self.loss_config = self.probe.loss_config

    def step(self, logits, hidden, step):
        # Chunk checkpointing receives both factors as explicit tensor inputs,
        # so backward replays the head selected here even after the next step.
        if self.model.config.independent_heads and step != self.first_projected_step:
            head = self.model.head_for_step(step)
            self.down_weight = head.down_proj.weight
            self.draft_weight = head.up_proj.weight
            if self.cache_frozen_weights:
                self.draft_weight = cast_frozen_weight(self.draft_weight)
        if step >= self.docs.shape[1]:
            if self.supervision_total is not None and self.active_step in (None, step):
                # Connect every trainable decoder on short ranks without erasing
                # any earlier supervised positions in the joint objective.
                zero = hidden[:, :1].float().sum()
                if self.model.config.independent_heads:
                    # Keep both private projections in the distributed backward.
                    zero = zero + self.draft_weight[0, 0] + self.down_weight[0, 0]
                self.loss = self.loss + zero * 0.0
            if not self.need_predictions:
                return None
            return (
                predict_chunks(
                    hidden, self.draft_weight, self.chunk_size, self.down_weight
                )
                if logits is None
                else logits.argmax(-1)
            )
        rows, mask = trajectory_targets(
            self.docs, self.valid, self.anchor_indices, step
        )
        if self.compact_target_indices is not None:
            rows = self.compact_target_indices[step - self.first_projected_step]
        width = mask.shape[1]
        self.step_metric_mask = self.valid_starts[:, :width] & mask
        self.step_candidate_mask = select_candidate_positions(
            self.step_metric_mask, self.candidate_train_stride, step
        )
        ids, loss = (
            masked_training_step(self, hidden, step, mask, rows)
            if self.masked_head
            else chunked_training_step(self, hidden, step, mask, rows)
            if self.chunk_size
            else self._dense_step(logits, hidden, step, mask, rows)
        )
        self._record_step_loss(step, loss, mask)
        if self.candidate_backward_recompute:
            # A complete TTT step owns one candidate backward, independently of
            # the main loss chunks/compaction. Do not retain their dense logits.
            candidate_hidden = hidden[:, :width]
            candidate_mask = self.step_candidate_mask
            if self.candidate_train_stride > 1:
                indices = candidate_mask[0].nonzero(as_tuple=True)[0]
                # One masked placeholder keeps distributed parameter gradients
                # connected when this rank has no candidate supervision.
                selected = indices if indices.numel() else slice(0, 1)
                candidate_hidden = candidate_hidden[:, selected]
                candidate_mask = candidate_mask[:, selected]
            counts = self.candidate_loss.add(
                candidate_hidden,
                self.draft_weight,
                candidate_mask,
                top_k=self.model.config.candidate_head_top_k,
                chunk_size=self.model.config.candidate_head_chunk_size,
                normalize=True,
                loss_scale=self.decay**step,
                collect_recall=self.collect_metrics,
            )
            self._record_candidate(counts)
        return ids

    def _record_step_loss(self, step, loss, mask):
        active = self.active_step in (None, step)
        if active:
            self.loss = self.loss + loss
        if self.supervision_total is None or (
            not active and self.position_losses is None
        ):
            return
        count = mask.sum(dtype=torch.float32)
        if active:
            self.supervision_total += count
        if self.position_losses is not None:
            # Include frozen positions for comparison, preserving the main
            # loss's mixture weights, TTT decay and per-step normalization.
            self.position_losses[step, 0] = loss.detach()
            self.position_losses[step, 1] = count > 0

    def _dense_step(self, logits, hidden, step, mask, rows):
        ids = (
            logits.argmax(-1) if self.need_predictions or self.collect_metrics else None
        )
        width = mask.shape[1]
        aligned = logits[:, :width]
        targets = self.targets[:, rows]
        loss, _ = compound_loss(
            aligned,
            targets,
            mask,
            torch.full_like(mask, step, dtype=torch.long),
            loss_config=self.loss_config,
            decay_fn=partial(exp_loss_decay, gamma=self.decay),
        )
        if self.metrics is not None:
            overlap = self.probe.overlap
            if overlap is None:
                overlap = _distribution_overlap(aligned, targets)
            self.metrics.update_aligned(
                ids[:, :width],
                self.target_ids[:, rows],
                overlap,
                step,
                valid=self.step_metric_mask,
            )
        self.add_candidate(
            hidden[:, :width],
            logits[:, :width],
            self.step_candidate_mask,
            normalize=True,
            loss_scale=self.decay**step,
        )
        return ids if self.need_predictions else None, loss

    def add_candidate(self, hidden, logits, mask, *, loss_scale, normalize=False):
        if self.candidate_loss is None or self.candidate_backward_recompute:
            return
        counts = self.candidate_loss.add(
            hidden,
            self.draft_weight,
            mask,
            top_k=self.model.config.candidate_head_top_k,
            chunk_size=self.model.config.candidate_head_chunk_size,
            teacher_logits=None if isinstance(logits, CandidateTeacher) else logits,
            teacher_distribution=logits
            if isinstance(logits, CandidateTeacher)
            else None,
            normalize=normalize,
            loss_scale=loss_scale,
            collect_recall=self.collect_metrics,
        )
        self._record_candidate(counts)

    def _record_candidate(self, counts):
        if self.collect_metrics:
            for name, value in zip(("kl", "recall", "total"), counts, strict=True):
                self.candidate_counts[name] += value.detach()

    def finish(self, predictions):
        total_loss = self.loss
        if self.loop_hs is not None:
            total_loss = total_loss + self.loop_hs_weight * self.loop_hs.loss
        if self.candidate_loss is not None:
            total_loss = (
                total_loss
                + self.model.config.candidate_head_loss_weight
                * self.candidate_loss.loss()
            )
        counts = (
            self.metrics.finish(total_loss)
            if self.metrics is not None
            else {
                "loss_sum": total_loss.detach().clone(),
                "loss_total": total_loss.new_ones(()),
            }
        )
        if self.supervision_total is not None:
            counts["supervision_total"] = self.supervision_total
        if self.position_losses is not None:
            for step, (value, total) in enumerate(self.position_losses):
                counts[f"position_{step}_loss_sum"] = value
                counts[f"position_{step}_loss_total"] = total
            # Weight each supervised position equally, regardless of token count.
            mean_sum, mean_total = self.position_losses.sum(dim=0)
            counts["mean_position_loss_sum"] = mean_sum
            counts["mean_position_loss_total"] = mean_total
        if self.metrics is not None and (
            self.candidate_loss is not None or self.loop_hs is not None
        ):
            counts.update(
                {
                    "draft_loss_sum": self.loss.detach(),
                    "draft_loss_total": self.loss.new_ones(()),
                }
            )
        if self.metrics is not None and self.loop_hs is not None:
            counts.update(
                {
                    "loop_hs_loss_sum": self.loop_hs.loss.detach(),
                    "loop_hs_loss_total": total_loss.new_ones(()),
                }
            )
        if self.metrics is not None and self.candidate_loss is not None:
            counts.update(
                {
                    "candidate_kl_sum": self.candidate_counts["kl"],
                    "candidate_kl_total": self.candidate_counts["total"],
                    "candidate_recall_sum": self.candidate_counts["recall"],
                    "candidate_recall_total": self.candidate_counts["total"],
                }
            )
        return predictions, total_loss, counts
