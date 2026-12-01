"""Latent LEAGLE emits one block of proposal distributions per verified prefix."""

import pytest
import torch

from speculators.models.leagle.sparse_candidates import SparseCandidateLogits
from speculators_eval.leagle_decoding import check_greedy_output, generate_speculative

from .test_leagle_offline_eval import make_real_models


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(187)
    torch.set_num_threads(1)


@pytest.mark.parametrize("steps", [1, 7])
@pytest.mark.parametrize("temperature", [0.0, 0.8])
@pytest.mark.parametrize(
    ("candidate", "rerank", "sparse"),
    [(False, False, False), (True, False, False), (True, True, True)],
)
def test_block_uses_one_anchor_and_one_readout(
    steps, temperature, candidate, rerank, sparse
):
    _, draft = make_real_models(
        reduced=True, candidate_head=candidate, candidate_rerank=rerank
    )
    draft.config.latent_rollout = True
    draft.set_inference_optimizations(sparse_candidates=sparse)
    events, states = [], []
    anchor = torch.tensor([[5]])
    context = torch.randn(1, 3, 32)
    readout = draft.candidate_head if candidate else draft.lm_head

    def observe_anchor(_module, args):
        torch.testing.assert_close(args[0], anchor)
        events.append("anchor")

    def observe_state(_module, _args, output):
        states.append(output)
        events.append("state")

    def observe_readout(_module, args):
        assert args[0].shape[1] == steps
        events.append("readout")

    handles = [
        draft.embed_tokens.register_forward_pre_hook(observe_anchor),
        draft.norm.register_forward_hook(observe_state),
        readout.register_forward_pre_hook(observe_readout),
    ]
    rng = torch.get_rng_state()
    try:
        ids, scores = draft.propose(
            context, anchor, num_tokens=steps, temperature=temperature
        )
    finally:
        for handle in handles:
            handle.remove()

    assert events == ["anchor"] + ["state"] * steps + ["readout"]
    # Independent row projections recover the same conditional distributions.
    rows = [draft._output_logits(state, candidate) for state in states]
    expected = (
        SparseCandidateLogits.concatenate(rows) if sparse else torch.cat(rows, dim=1)
    )
    torch.set_rng_state(rng)
    expected_ids, expected_scores = draft._sample_proposal(expected, temperature)
    torch.testing.assert_close(ids, expected_ids)
    if sparse:
        assert scores.vocab_size == expected_scores.vocab_size == 32
        torch.testing.assert_close(scores.indices, expected_scores.indices)
        torch.testing.assert_close(scores.values, expected_scores.values)
    else:
        torch.testing.assert_close(scores, expected_scores)


def test_latent_block_rollout_with_cached_prefix_matches_greedy_target():
    target, draft = make_real_models(reduced=True)
    draft.config.latent_rollout = True
    draft.set_inference_optimizations(static_kv=True, reuse_rollout_buffers=True)
    inputs = torch.tensor([[5, 9, 2]])
    result = generate_speculative(
        target, draft, inputs, spec_tokens=7, max_new_tokens=19
    )
    check_greedy_output(target, inputs, result, 19, [])
    assert len(result.proposal_lengths) > 1
