"""Masks for parallel training of independent autoregressive trajectories."""

import torch


def trajectory_mask(
    document_ids, position_ids, step, sliding_window=None, anchor_indices=None
):
    """KV layout: full target context, then one row per trajectory per token step.

    EAGLE's shift_batch pairs each anchor token with the preceding context row.
    A query maps to its packed anchor via anchor_indices (identity by default).
    It may read that verified prefix and only its own draft trajectory. Later
    TTT steps never reveal more teacher context.
    """
    length = document_ids.numel()
    trajectories = length if anchor_indices is None else anchor_indices.numel()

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
            query_pos = position_ids[anchor] + step
            context = context & (position_ids[index] - 1 > query_pos - sliding_window)
            draft_step = draft_offset // trajectories
            own_draft = own_draft & (draft_step > step - sliding_window)
        # Keep the current draft diagonal even for padding, avoiding all-masked
        # softmax rows. Padding is excluded from both targets and context.
        return (q < trajectories) & (context | own_draft)

    return mask_mod


def rollout_mask(context_positions, query_position, step, sliding_window=None):
    """Mask for one real draft trajectory (one query, no packed documents)."""
    context_length = context_positions.numel()

    def mask_mod(_b, _h, _q, kv):
        context_index = torch.clamp(kv, max=context_length - 1)
        key_position = torch.where(
            kv < context_length,
            context_positions[context_index],
            query_position - step + kv - context_length,
        )
        visible = key_position <= query_position
        if sliding_window is not None:
            visible = visible & (key_position > query_position - sliding_window)
        return visible

    return mask_mod
