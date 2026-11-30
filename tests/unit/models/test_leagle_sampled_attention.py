"""Compact trajectory rows preserve full-prefix visibility and draft isolation."""

import copy

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from speculators.models.leagle.attention import trajectory_mask
from speculators.models.leagle.sparse_attention import (
    TrajectoryAttention,
    trajectory_attention,
)

from .test_leagle import batch, forward_logits, make_model


@pytest.mark.parametrize(
    "rope",
    [
        {"rope_type": "dynamic", "factor": 8.0},
        {
            "rope_type": "longrope",
            "factor": 4.0,
            "original_max_position_embeddings": 8,
            "short_factor": [1.0, 1.0],
            "long_factor": [8.0, 8.0],
        },
    ],
)
def test_sampled_trajectory_preserves_full_length_rope_scaling(rope):
    full = make_model(layers=1, loops=1).eval()
    decoder = Qwen3Config(
        hidden_size=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=8,
        rope_scaling=rope,
    )
    full.rotary_emb = Qwen3RotaryEmbedding(decoder)
    sampled = copy.deepcopy(full)
    inputs = batch(length=6)
    # Only position 3 is eligible. At step 3 the full batch's furthest
    # position reaches 8 and triggers a change to the RoPE scale.
    inputs["loss_mask"] = torch.tensor([[0, 0, 1, 0, 0, 0]])
    expected, _ = forward_logits(full, inputs, ttt_steps=4, teacher_forcing=True)
    result, _ = forward_logits(
        sampled, inputs, ttt_steps=4, teacher_forcing=True, max_anchors=1
    )
    torch.testing.assert_close(result, expected[:, :, 2:3])
    torch.testing.assert_close(sampled.rotary_emb.inv_freq, full.rotary_emb.inv_freq)


@pytest.mark.parametrize("window", [None, 3])
def test_sampled_mask_and_chunked_attention_match_full_trajectories(window):
    docs = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, -1])
    positions = torch.tensor([1, 2, 3, 4, 1, 2, 3, 4, 0])
    anchors = torch.tensor([2, 4, 7])
    length, lanes, step = docs.numel(), anchors.numel(), 2
    context_ids = torch.arange(length)
    draft_ids = ((torch.arange(step + 1) + 1)[:, None] * length + anchors).flatten()
    expected_mask = trajectory_mask(docs, positions, step, window)(
        None, None, anchors[:, None], torch.cat([context_ids, draft_ids])[None, :]
    )
    sampled_mask = trajectory_mask(docs, positions, step, window, anchors)(
        None, None, torch.arange(lanes)[:, None], torch.arange(expected_mask.shape[1])
    )
    torch.testing.assert_close(sampled_mask, expected_mask)

    module = make_model(layers=1, attention="sdpa").layers[0].self_attn
    generator = torch.Generator().manual_seed(123)
    query, context_k, context_v, draft_k, draft_v = [
        torch.randn(1, heads, size, 4, generator=generator, requires_grad=True)
        for heads, size in (
            (4, lanes),
            (2, length),
            (2, length),
            (2, lanes * (step + 1)),
            (2, lanes * (step + 1)),
        )
    ]
    layout = TrajectoryAttention(
        docs, positions, step, window, 2, anchor_indices=anchors
    )
    tensors = (query, context_k, context_v, draft_k, draft_v)
    actual = trajectory_attention(module, layout, *tensors)
    reference = scaled_dot_product_attention(
        query,
        torch.cat([context_k, draft_k], dim=-2).repeat_interleave(2, dim=1),
        torch.cat([context_v, draft_v], dim=-2).repeat_interleave(2, dim=1),
        attn_mask=expected_mask,
    ).transpose(1, 2)
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), tensors),
        torch.autograd.grad(reference.sum(), tensors),
    )
