"""Packed trajectory sampling, target alignment and training diagnostics."""

import torch

from speculators.losses import tv_loss as fused_tv_loss
from speculators.losses.eager import tv_loss
from speculators.models.metrics import tv_loss_fused_or_eager


def sample_training_anchors(document_ids, loss_mask, max_anchors, *, training):
    """Choose packed starts once per forward, holding validation subsets fixed."""
    if max_anchors is None or max_anchors == 0:
        return None
    if not isinstance(max_anchors, int) or max_anchors < 0:
        raise ValueError("max_anchors must be a nonnegative integer")
    eligible = document_ids[0] >= 0
    if loss_mask is not None:
        eligible = eligible & loss_mask[0].bool()
    indices = eligible.nonzero(as_tuple=True)[0]
    if indices.numel() > max_anchors:
        generator = (
            None if training else torch.Generator(device=indices.device).manual_seed(0)
        )
        selection = torch.randperm(
            indices.numel(), device=indices.device, generator=generator
        )[:max_anchors]
        return indices[selection].sort().values
    if indices.numel() == document_ids.shape[1]:
        return None  # Every position is eligible; use the full-sequence path.
    # An empty pack still needs a forward/backward pass on every training rank.
    return indices if indices.numel() else indices.new_zeros(1)


def trajectory_targets(docs, valid, anchors, step):
    """Align draft rows with their packed teacher rows and main-loss mask."""
    length = docs.shape[1]
    if anchors is None:
        rows = slice(step, None)
        width = max(0, length - step)
        return rows, valid[:, rows] & (docs[:, :width] == docs[:, rows])
    positions = anchors + step
    rows = positions.clamp(max=length - 1)
    supervised = (
        (positions < length)
        & valid[:, anchors]
        & valid[:, rows]
        & (docs[:, anchors] == docs[:, rows])
    )
    return rows, supervised


class TVOverlapProbe:
    """Observe an existing TV result without changing its value or autograd graph.

    Only known TV implementations have the required ``TV = 1 - overlap``
    contract. Custom losses and objectives without TV keep the metric fallback.
    Retain only the detached per-position vector, never vocabulary activations.
    """

    def __init__(self, loss_config):
        self.loss_config = loss_config
        self.overlap = None
        if loss_config is not None and "tv" in loss_config:
            function, weight = loss_config["tv"]
            if function in (tv_loss, tv_loss_fused_or_eager, fused_tv_loss):
                self.function = function
                self.loss_config = dict(loss_config)
                self.loss_config["tv"] = (self._observe, weight)

    def _observe(self, logits, targets):
        value = self.function(logits, targets)
        self.overlap = (1.0 - value.detach()).clamp(0, 1)
        return value
