"""Check the tensors reaching attention and the verified sampled outputs."""

from unittest.mock import patch

import pytest
import torch
from torch.nn import functional

from speculators.models.leagle import decode_attention, fused_input
from speculators_eval.leagle_decoding import generate_speculative
from speculators_eval.reporting import EvalStats

from .test_leagle_offline_eval import make_real_models


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(42)


@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("window", [1, 3, 8, 2048])
def test_only_visible_rows_reach_single_query_attention(window, static):
    _, draft = make_real_models(reduced=False)
    draft.layers[0].self_attn.sliding_window = window
    length = 8192 if window == 2048 else 3
    inputs = torch.randn(1, length, 32), torch.tensor([[7]])
    baseline = draft.propose(*inputs, num_tokens=7)
    draft.set_inference_optimizations(swa_window_kv=True, static_kv=static)
    calls = []
    sdpa = functional.scaled_dot_product_attention

    def record(q, k, v, **opts):
        assert opts.get("attn_mask") is None
        assert not opts.get("is_causal", False)
        assert q.shape[-2] == 1
        assert k.shape == v.shape
        calls.append(k.shape[-2])
        return sdpa(q, k, v, **opts)

    with (
        patch.object(
            draft, "_create_mask", side_effect=AssertionError("unexpected mask")
        ),
        patch.object(functional, "scaled_dot_product_attention", record),
    ):
        result = draft.propose(*inputs, num_tokens=7)
    torch.testing.assert_close(result, baseline)
    assert calls == [min(window, length + step) for step in range(1, 8)]


@pytest.mark.parametrize("window", [None, 4])
def test_single_query_dispatch_preserves_gqa_and_scaling(window):
    _, draft = make_real_models()
    attention = draft.layers[0].self_attn
    attention.sliding_window = window
    inputs = torch.randn(1, 6, 32), torch.tensor([[7]])
    reference = draft.propose(*inputs)
    draft.set_inference_optimizations(decode_attention=True)
    lengths = []

    def kernel(query, key, value, scaling):
        assert query.shape[1] == 2 * key.shape[1]
        assert scaling == attention.scaling
        lengths.append(key.shape[-2])
        return functional.scaled_dot_product_attention(
            query, key, value, enable_gqa=True, scale=scaling
        ).transpose(1, 2)

    with patch.object(decode_attention, "decode_attention", kernel):
        result = draft.propose(*inputs)
    torch.testing.assert_close(reference, result)
    assert lengths == ([window] * 7 if window else list(range(7, 14)))


@pytest.mark.parametrize("width", [1, 3])
def test_dynamic_masks_keep_irregular_visibility_and_block_offsets(width):
    _, draft = make_real_models(leagle_block_size=width)
    draft.layers[0].self_attn.sliding_window = 4
    inputs = torch.randn(1, 6, 32), torch.tensor([[7]])
    positions = torch.tensor([[1, 2, 3, 12, 6, 8]]) if width == 1 else None
    baseline = draft.propose(*inputs, position_ids=positions)
    draft.set_inference_optimizations(decode_attention=True, shared_rollout=True)
    with (
        patch.object(draft, "_create_mask", wraps=draft._create_mask) as masks,
        patch.object(decode_attention, "decode_attention", side_effect=AssertionError),
    ):
        result = draft.propose(*inputs, position_ids=positions)
    torch.testing.assert_close(result, baseline)
    assert masks.call_count == (7 if width == 1 else 3)


@pytest.mark.parametrize("temperature", [0.0, 0.7, 1.0])
@pytest.mark.parametrize("sparse", [False, True])
def test_swa_optimizations_preserve_verified_outputs_and_observed_counts(
    temperature, sparse
):
    target, draft = make_real_models(
        reduced=True, candidate_head=True, candidate_rerank=sparse
    )
    draft.layers[0].self_attn.sliding_window = 4
    prompt = torch.tensor([[6, 1, 3, 5, 9, 2]])
    options = {"temperature": temperature, "spec_tokens": 7, "max_new_tokens": 32}
    draft.set_inference_optimizations(sparse_candidates=sparse)
    torch.manual_seed(53)
    reference = generate_speculative(target, draft, prompt, **options)
    reference_rng = torch.get_rng_state()
    draft.set_inference_optimizations(
        sparse_candidates=sparse,
        swa_ring_kv=True,
        decode_attention=True,
        fused_input=True,
        fast_temp_one=True,
        fused_sampling=True,
        skip_prob_diagnostics=True,
        fused_ffn=True,
        fused_qk_rope=True,
        fused_add_rms_norm=True,
        reduce_host_sync=True,
    )
    torch.manual_seed(53)
    with (
        patch.object(fused_input, "fused_input", wraps=fused_input.fused_input) as fuse,
        patch.object(
            torch, "minimum", side_effect=AssertionError("unexpected overlap")
        ),
    ):
        result = generate_speculative(target, draft, prompt, **options)
    assert fuse.call_count == sum(result.proposal_lengths)
    assert torch.equal(result.output_ids, reference.output_ids)
    assert torch.equal(torch.get_rng_state(), reference_rng)
    assert result.proposal_lengths == reference.proposal_lengths
    assert result.accepted_draft_lengths == reference.accepted_draft_lengths
    assert result.accept_prob_lists == result.support_accept_rate_lists == []
    assert any(
        a < n
        for a, n in zip(
            result.accepted_draft_lengths, result.proposal_lengths, strict=True
        )
    )
    stats = EvalStats(probability_diagnostics_available=False)
    stats.add_response(result)
    assert stats.num_accepted_draft_tokens == sum(reference.accepted_draft_lengths)
    assert stats.position_accept_rates
    assert (
        stats.position_accept_prob_means
        == stats.position_support_accept_rate_means
        == []
    )
