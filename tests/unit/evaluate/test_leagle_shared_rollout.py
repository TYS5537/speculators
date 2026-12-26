"""Shared LEAGLE rollouts must preserve verification and sampling across rounds."""

import pytest
import torch

from speculators_eval.eagle_cache import LEagleCachedProposer
from speculators_eval.leagle_decoding import check_greedy_output, generate_speculative

from .test_leagle_offline_eval import make_real_models


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(42)


@pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize(
    ("reuse", "combined", "reduced", "dtype"),
    [
        (False, False, False, torch.float32),
        (True, False, False, torch.float32),
        (True, True, False, torch.float32),
        (True, True, False, torch.bfloat16),
        (True, True, True, torch.float32),
    ],
)
def test_seven_step_slimspec_rollout_and_short_tail(
    temperature, reuse, combined, reduced, dtype
):
    # A reduced draft vocabulary also exercises partial acceptance and rollback
    # when the target samples replacement tokens outside the draft vocabulary.
    target, draft = make_real_models(
        reduced=reduced, candidate_head=True, candidate_rerank=False
    )
    target, draft = target.to(dtype), draft.to(dtype)
    inputs = torch.tensor([[5, 9, 2]])
    options = {
        "temperature": temperature,
        "spec_tokens": 7,
        "max_new_tokens": 19,
        "draft_kv_reuse": reuse,
    }
    torch.manual_seed(57)
    expected = generate_speculative(target, draft, inputs, **options)
    expected_rng = torch.get_rng_state()
    draft.set_inference_optimizations(
        shared_rollout=True,
        static_kv=combined,
        reuse_rollout_buffers=combined,
        fused_ffn=combined,
        reduce_host_sync=combined,
    )
    torch.manual_seed(57)
    actual = generate_speculative(target, draft, inputs, **options)
    torch.testing.assert_close(vars(actual), vars(expected))
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert actual.proposal_lengths[0] == 7
    assert actual.proposal_lengths[-1] < 7
    if temperature == 0:
        assert actual.accepted_draft_lengths[0] < 7
        check_greedy_output(target, inputs, actual, 19, [])
    elif reduced:
        assert any(
            0 < accepted < proposed
            for accepted, proposed in zip(
                actual.accepted_draft_lengths, actual.proposal_lengths, strict=True
            )
        )


@pytest.mark.parametrize("window", [None, 4])
def test_direct_rollout_keeps_position_visibility_and_optional_scores(window):
    _, draft = make_real_models(layers=2, loops=2)
    for layer in draft.layers:
        layer.self_attn.sliding_window = window
    hidden = torch.randn(1, 6, 32)
    anchor = torch.tensor([[5]])
    # One future row stays masked for the first few draft positions.
    positions = torch.tensor([[2, 3, 4, 10, 5, 6]])
    expected = draft.propose(hidden, anchor, position_ids=positions)
    draft.set_inference_optimizations(shared_rollout=True)
    actual = draft.propose(hidden, anchor, position_ids=positions)
    torch.testing.assert_close(actual, expected)
    short, scores = draft.propose(
        hidden, anchor, position_ids=positions, num_tokens=3, return_logits=False
    )
    assert scores is None
    torch.testing.assert_close(short, expected[0][:, :3])


@pytest.mark.parametrize("width", [1, 3])
def test_shared_rollout_batches_rotary_positions_and_reuses_prefix(width):
    _, draft = make_real_models(leagle_block_size=width)
    states = torch.randn(1, 8, 32)
    tokens = torch.randint(0, 32, (1, 9))
    expected = draft.propose(states[:, :5], tokens[:, 5:6], num_tokens=7)
    draft.set_inference_optimizations(shared_rollout=True)
    positions = []

    def record(module, inputs):
        positions.append(inputs[1].flatten().tolist())

    with draft.rotary_emb.register_forward_pre_hook(record):
        actual = draft.propose(states[:, :5], tokens[:, 5:6], num_tokens=7)
        torch.testing.assert_close(actual, expected)
        assert positions == [[*range(5), *range(5, 12, width)]]
        draft.set_inference_optimizations(
            shared_rollout=True, reuse_rollout_buffers=True
        )
        cached = LEagleCachedProposer(draft, capacity=14)
        previous = 0
        for length, count in [(5, 7), (8, 2)]:
            positions.clear()
            result = cached(
                draft,
                hidden_states=states[:, :length],
                input_ids=tokens[:, : length + 1],
                position_ids=torch.arange(length)[None],
                num_tokens=count,
            )
            assert positions == [
                list(range(previous, length)),
                list(range(length, length + count, width)),
            ]
            if not previous:
                torch.testing.assert_close(result, expected)
            previous = length


def test_shared_rollout_cannot_cache_dynamic_rope():
    _, draft = make_real_models()
    draft.rotary_emb.rope_type = "dynamic"
    with pytest.raises(ValueError, match="position-independent"):
        draft.set_inference_optimizations(shared_rollout=True)
