"""Continuous token feedback and its detached per-transition training targets."""

import math

import torch
from torch import nn
from torch.nn import functional

from speculators.models.leagle.training import trajectory_targets


class LatentFeedback(nn.Module):
    """Predict the token half of the input projection from a draft readout state."""

    def __init__(self, hidden_size, rank):
        super().__init__()
        if rank < 1:
            raise ValueError("Latent feedback rank must be positive")
        self.down_proj = nn.Linear(hidden_size, rank, bias=False)
        self.up_proj = nn.Linear(rank, hidden_size, bias=False)
        nn.init.zeros_(self.up_proj.weight)

    def forward(self, normalized):
        return self.up_proj(functional.silu(self.down_proj(normalized)))

    def validate_weights(self):
        for parameter in self.parameters():
            if parameter.is_meta or not torch.isfinite(parameter).all().item():
                raise ValueError("Latent feedback weights are missing or non-finite")


@torch.no_grad()
def feedback_tokens(logits, top_k):
    """Keep only the IDs and conditional probabilities needed after a head chunk."""
    if top_k == 1:
        return logits.argmax(-1, keepdim=True), None
    scores, ids = logits.topk(top_k, dim=-1, sorted=False)
    return ids, scores.softmax(-1, dtype=torch.float32)


class FeedbackDistillation:
    """Fit the token contribution on transitions with two supervised endpoints."""

    def __init__(
        self,
        model,
        docs,
        loss_mask,
        anchor_indices,
        *,
        top_k,
        weight,
        decay,
        chunk_size,
    ):
        if (
            not isinstance(top_k, int)
            or not 1 <= top_k <= model.draft_vocab_size
            or not isinstance(chunk_size, int)
            or chunk_size < 1
        ):
            raise ValueError("Invalid latent feedback top-k or loss chunk size")
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(
                "Latent feedback loss weight must be finite and nonnegative"
            )
        self.model, self.docs = model, docs
        self.valid = docs >= 0
        if loss_mask is not None:
            self.valid = self.valid & loss_mask.bool()
        self.anchors = anchor_indices
        self.top_k, self.weight = top_k, weight
        self.decay, self.chunk_size = decay, chunk_size
        self.transitions = []
        self.error_sum = docs.new_zeros((), dtype=torch.float32)
        self.count = self.error_sum.clone()
        self.loss = self.error_sum.clone()

    def register(self, prediction):
        """Remember the actual feedback from the rollout, without rerunning the MLP."""
        if self.weight == 0:
            return
        step = len(self.transitions)
        _, current = trajectory_targets(self.docs, self.valid, self.anchors, step)
        _, following = trajectory_targets(self.docs, self.valid, self.anchors, step + 1)
        width = following.shape[1]
        starts = self.valid if self.anchors is None else self.valid[:, self.anchors]
        valid = starts[:, :width] & current[:, :width] & following
        valid = functional.pad(valid, (0, prediction.shape[1] - width))
        count = valid.sum(dtype=torch.float32)
        self.transitions.append(
            (prediction, valid, self.decay**step / count.clamp_min(1))
        )
        self.count = self.count + count

    def active(self, step):
        return self.weight > 0 and step < len(self.transitions)

    @torch.no_grad()
    def _target(self, ids, probabilities):
        # Linearity lets the soft target average normalized embeddings first and
        # project just once per position. Bound both token and top-k lookup rows.
        ids = self.model._target_token_ids(ids)  # noqa: SLF001
        if probabilities is None:
            embeddings = self.model.embed_norm(self.model.embed_tokens(ids.squeeze(-1)))
        else:
            group = max(1, self.chunk_size // max(1, ids.shape[0]))
            embeddings = None
            for start in range(0, ids.shape[-1], group):
                columns = slice(start, start + group)
                values = self.model.embed_norm(self.model.embed_tokens(ids[:, columns]))
                part = (probabilities[:, columns, None] * values.float()).sum(dim=1)
                embeddings = part if embeddings is None else embeddings + part
            embeddings = embeddings.to(self.model.input_fc.weight.dtype)
        token_weight = self.model.input_fc.weight[:, : self.model.hidden_size]
        return functional.linear(embeddings, token_weight).float()

    def consume(self, step, rows, labels):
        """Consume compact labels from a main-loss chunk in rollout row order."""
        prediction, mask, scale = self.transitions[step]
        valid = mask[:, rows][0]
        selected = valid.nonzero(as_tuple=True)[0]
        if not selected.numel():
            return
        ids, probabilities = labels
        target = self._target(
            ids[0, selected],
            None if probabilities is None else probabilities[0, selected],
        )
        values = prediction[:, rows][0, selected].float()
        error = (values - target).square().mean(dim=-1).sum()
        self.loss = self.loss + error * scale
        self.error_sum = self.error_sum + error.detach()

    def add(self, step, hidden, logits=None):
        """Use an existing dense readout, or project bounded rows for stage two."""
        if not self.active(step):
            return
        if logits is not None:
            for start in range(0, logits.shape[1], self.chunk_size):
                rows = slice(start, start + self.chunk_size)
                self.consume(step, rows, feedback_tokens(logits[:, rows], self.top_k))
            return
        _, mask, _ = self.transitions[step]
        indices = mask[0].nonzero(as_tuple=True)[0]
        for start in range(0, indices.numel(), self.chunk_size):
            rows = indices[start : start + self.chunk_size]
            with torch.no_grad():
                scores = self.model.lm_head(hidden[:, rows])
                labels = feedback_tokens(scores, self.top_k)
            self.consume(step, rows, labels)

    def candidate_observer(self, step, indices):
        """Read each frozen draft teacher chunk before stage-two KL releases it."""
        training_grad = torch.is_grad_enabled()

        def observe(start, scores):
            rows = indices[start : start + scores.shape[0]]
            labels = feedback_tokens(scores.unsqueeze(0), self.top_k)
            # Candidate KL accumulates manual gradients under no_grad. Only the
            # loss on the already-predicted feedback needs the caller's grad mode.
            with torch.set_grad_enabled(training_grad):
                self.consume(step, rows, labels)

        return observe

    def finish(self, result):
        predictions, original_loss, metrics = result
        # Keep parameters in the DDP graph when K=1 or a rank has no valid pair.
        feedback_loss = self.loss
        if torch.is_grad_enabled() and not feedback_loss.requires_grad:
            feedback_loss = feedback_loss + sum(
                parameter.flatten()[0] * 0
                for parameter in self.model.feedback_mlp.parameters()
            )
        loss = original_loss + self.weight * feedback_loss
        metrics["loss_sum"] = loss.detach()
        metrics["latent_feedback_mse_sum"] = self.error_sum
        metrics["latent_feedback_mse_total"] = self.count
        return predictions, loss, metrics
