"""Masks for parallel training of independent autoregressive trajectories."""

from bisect import bisect_right
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DecodePlan:
    """One query, with every key in the indicated suffix visible."""

    window: int | None
    use_kernel: bool


def _first_visible_step(step, window, block_offsets):
    """Map the open lower bound in token positions to a compact KV row."""
    if window is None:
        return 0
    if block_offsets is None:
        return step - window + 1
    # Positions are ordered Python integers. Resolve the boundary once, without
    # materializing a tensor of offsets on the device for every query chunk.
    return bisect_right(block_offsets, block_offsets[step] - window, hi=step + 1)


def trajectory_mask(
    document_ids,
    position_ids,
    step,
    sliding_window=None,
    anchor_indices=None,
    block_offsets: tuple[int, ...] | None = None,
):
    """KV layout: full target context, then one row per trajectory per decoder call.

    EAGLE's shift_batch pairs each anchor token with the preceding context row.
    A query maps to its packed anchor via anchor_indices (identity by default).
    It may read that verified prefix and only its own draft trajectory. Later
    TTT steps never reveal more teacher context. In block mode, step indexes
    the cache and block_offsets[step] gives the query's token distance.
    """
    length = document_ids.numel()
    trajectories = length if anchor_indices is None else anchor_indices.numel()
    offset = step if block_offsets is None else block_offsets[step]
    first = _first_visible_step(step, sliding_window, block_offsets)

    def mask_mod(_b, _h, q, kv):
        # FlexAttention can evaluate the mask for padded block indices.
        lane = q.clamp(max=trajectories - 1)
        anchor = lane if anchor_indices is None else anchor_indices[lane]
        index = kv.clamp(max=length - 1)
        is_context = kv < length
        same_doc = (document_ids[anchor] == document_ids[index]) & (
            document_ids[anchor] >= 0
        )
        context = is_context & (index <= anchor) & same_doc
        draft_offset = kv - length
        own_draft = (~is_context) & (draft_offset % trajectories == q)
        if sliding_window is not None:
            query_pos = position_ids[anchor] + offset
            context = context & (position_ids[index] - 1 > query_pos - sliding_window)
            draft_step = draft_offset // trajectories
            own_draft = own_draft & (draft_step >= first)
        # Keep the current draft diagonal even for padding, avoiding all-masked
        # softmax rows. Padding is excluded from both targets and context.
        return (q < trajectories) & (context | own_draft)

    return mask_mod


def rollout_mask(
    context_positions,
    query_position,
    step,
    sliding_window=None,
    block_offsets: tuple[int, ...] | None = None,
):
    """Mask for one real draft trajectory (one query, no packed documents)."""
    context_length = context_positions.numel()
    first = _first_visible_step(step, sliding_window, block_offsets)

    def mask_mod(_b, _h, _q, kv):
        context_index = torch.clamp(kv, max=context_length - 1)
        key_position = context_positions[context_index]
        visible = key_position <= query_position
        draft_step = kv - context_length
        draft_visible = draft_step <= step
        if sliding_window is not None:
            visible = visible & (key_position > query_position - sliding_window)
            draft_visible = draft_visible & (draft_step >= first)
        return torch.where(kv < context_length, visible, draft_visible)

    return mask_mod
