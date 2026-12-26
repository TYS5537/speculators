"""Reusing q must preserve sampling, rejection correction and RNG consumption."""

import pytest
import torch

from speculators.models.leagle.proposal_probs import DraftProbabilities
from speculators.proposals.sampling import logits_to_probs
from speculators_eval import leagle_decoding as decoding

from .test_leagle_offline_eval import make_real_models


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(42)


def test_probability_storage_without_a_softmax_out_kernel(monkeypatch):
    logits = torch.tensor([[[1.0, 2.0, -5.0]]], dtype=torch.bfloat16)
    out = torch.empty_like(logits, dtype=torch.float32)
    expected = logits_to_probs(logits, 0.8)
    softmax = torch.softmax

    def allocating_only(scores, dim, **kwargs):
        if "out" in kwargs:
            raise NotImplementedError
        return softmax(scores, dim=dim)

    monkeypatch.setattr(torch, "softmax", allocating_only)
    assert logits_to_probs(logits, 0.8, out=out) is out
    assert torch.equal(out, expected)
    with pytest.raises(ValueError, match="FP32 storage"):
        logits_to_probs(logits, 0.8, out=out[..., :-1])
    with pytest.raises(ValueError, match="FP32 storage"):
        logits_to_probs(logits, 0.8, out=out.bfloat16())


def test_reuse_does_not_change_custom_proposer_or_allocate_for_greedy(monkeypatch):
    target, draft = make_real_models(reduced=False)
    draft.set_inference_optimizations(reuse_draft_probs=True)

    def unexpected_allocation(*args):
        pytest.fail("This path must not allocate a probability buffer")

    def custom(
        model, *, hidden_states, input_ids, position_ids, num_tokens, temperature
    ):
        return model.propose(
            hidden_states,
            input_ids[:, -1:],
            position_ids=position_ids,
            num_tokens=num_tokens,
            temperature=temperature,
        )

    monkeypatch.setattr(DraftProbabilities, "allocate", unexpected_allocation)
    inputs = torch.tensor([[5, 9, 2]])
    for temperature, propose, budget in [
        (0.0, None, 9),
        (0.8, custom, 9),
        (0.8, None, 2),
    ]:
        actual = decoding.generate_speculative(
            target,
            draft,
            inputs,
            max_new_tokens=budget,
            temperature=temperature,
            propose=propose,
        )
        assert actual.output_ids.shape[1] == inputs.shape[1] + budget


@pytest.mark.parametrize("temperature", [0.7, 1.0])
@pytest.mark.parametrize("prefix_cache", [False, True])
@pytest.mark.parametrize(
    ("reduced", "rerank", "sparse", "width", "dtype"),
    [
        (False, False, False, 1, torch.float32),
        (True, False, False, 1, torch.bfloat16),
        (True, True, False, 1, torch.float32),
        (True, True, True, 1, torch.bfloat16),
        (False, False, False, 3, torch.float32),
    ],
)
def test_sampled_rollout_matches_logits(
    temperature, prefix_cache, reduced, rerank, sparse, width, dtype
):
    target, draft = make_real_models(
        reduced=reduced,
        candidate_head=True,
        candidate_rerank=rerank,
        leagle_block_size=width,
    )
    target, draft = target.to(dtype), draft.to(dtype)
    inputs = torch.tensor([[5, 9, 2]])
    options = {
        "spec_tokens": 7,
        "max_new_tokens": 19,
        "draft_kv_reuse": prefix_cache,
        "temperature": temperature,
    }
    draft.set_inference_optimizations(sparse_candidates=sparse)
    torch.manual_seed(57)
    expected = decoding.generate_speculative(target, draft, inputs, **options)
    expected_rng = torch.get_rng_state()
    draft.set_inference_optimizations(sparse_candidates=sparse, reuse_draft_probs=True)
    torch.manual_seed(57)
    actual = decoding.generate_speculative(target, draft, inputs, **options)
    torch.testing.assert_close(vars(actual), vars(expected), rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert actual.proposal_lengths[0] == 7
    assert actual.proposal_lengths[-1] < 7


@pytest.mark.parametrize("sparse", [True, False])
def test_probability_rows_match_proposal_logits_and_ignore_stale_tail(sparse):
    _, draft = make_real_models(
        reduced=True, candidate_head=True, candidate_rerank=sparse
    )
    draft.set_inference_optimizations(sparse_candidates=sparse, reuse_draft_probs=True)
    hidden, anchor = torch.randn(1, 6, 32), torch.tensor([[5]])
    buffer = DraftProbabilities.allocate(draft, 7, hidden.device)
    for count in (7, 2):
        kwargs = {"temperature": 0.8, "num_tokens": count}
        torch.manual_seed(57)
        expected, logits = draft.propose(hidden, anchor, **kwargs)
        torch.manual_seed(57)
        ids, cached = draft.propose(hidden, anchor, probability_buffer=buffer, **kwargs)
        assert torch.equal(ids, expected)
        assert cached.values.data_ptr() == buffer.values.data_ptr()
        if sparse:
            assert torch.equal(cached.indices, logits.indices)
            logits = logits.values
        else:
            assert cached.indices is None
        assert torch.equal(cached.values, logits_to_probs(logits, 0.8))


@pytest.mark.parametrize("reuse", [True, False])
def test_only_target_softmax_remains_in_verification(monkeypatch, reuse):
    target, draft = make_real_models(reduced=False)
    draft.set_inference_optimizations(reuse_draft_probs=reuse)
    rows = []

    def count_rows(logits, temperature):
        rows.append(logits.shape[1])
        return logits_to_probs(logits, temperature)

    monkeypatch.setattr(decoding, "logits_to_probs", count_rows)
    result = decoding.generate_speculative(
        target, draft, torch.tensor([[3, 1]]), max_new_tokens=9, temperature=1.0
    )
    assert rows == [
        width
        for count in result.proposal_lengths
        for width in ([count + 1] if reuse or not count else [count + 1, count])
    ]


@pytest.mark.parametrize("temperature", [0.0, 0.8])
def test_combined_slimspec_shared_optimizations(temperature):
    target, draft = make_real_models(
        reduced=True, candidate_head=True, candidate_rerank=False
    )
    inputs = torch.tensor([[5, 9, 2]])
    options = {"spec_tokens": 7, "max_new_tokens": 19, "temperature": temperature}
    torch.manual_seed(57)
    expected = decoding.generate_speculative(target, draft, inputs, **options)
    expected_rng = torch.get_rng_state()
    draft.set_inference_optimizations(
        reuse_draft_probs=True,
        fused_add_rms_norm=True,
        fused_qk_rope=True,
        fused_ffn=True,
        reduce_host_sync=True,
        reuse_rollout_buffers=True,
    )
    torch.manual_seed(57)
    actual = decoding.generate_speculative(target, draft, inputs, **options)
    torch.testing.assert_close(vars(actual), vars(expected))
    assert torch.equal(torch.get_rng_state(), expected_rng)
