"""Fewer device reads must preserve acceptance, stopping, diagnostics and RNG."""

from types import SimpleNamespace

import pytest
import torch

from speculators_eval import leagle_decoding as decoding

from .test_eagle_sampling import SampledControlledDraft
from .test_leagle_offline_eval import ControlledDraft, CountingTarget, make_real_models


def _run(target, draft, inputs, **kwargs):
    torch.manual_seed(57)
    response = decoding.generate_speculative(target, draft, inputs, **kwargs)
    return vars(response), torch.get_rng_state()


@pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize(
    ("budget", "reject_at", "stops"),
    [
        (2, None, []),  # Target-only final round.
        (17, None, None),
        (17, None, [2]),  # Prefill anchor.
        (17, None, [7, 4]),  # Stop at the first accepted EOS.
        (17, None, [10]),  # All-accepted bonus.
        (17, 0, [3]),  # Rejection replacement.
        (17, 2, [63]),  # A rejected EOS cannot stop generation.
        (17, 2, [6, 63]),
    ],
)
def test_reduced_sync_matches_rollbacks_and_stops(
    temperature, budget, reject_at, stops
):
    model = SampledControlledDraft if temperature else ControlledDraft
    draft = model(reject_at=reject_at, rejected_id=63).eval()
    inputs = torch.tensor([[0, 1]])
    kwargs = {
        "max_new_tokens": budget,
        "temperature": temperature,
        "stop_token_ids": stops,
    }
    expected = _run(CountingTarget().eval(), draft, inputs, **kwargs)
    draft.reduce_host_sync = True
    actual = _run(CountingTarget().eval(), draft, inputs, **kwargs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize("reuse", [False, True])
def test_native_proposals_keep_results_and_rng(temperature, reuse, monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(41)
    target, draft = make_real_models(candidate_head=True, candidate_rerank=False)
    inputs = torch.tensor([[5, 9, 2]])
    kwargs = {
        "max_new_tokens": 19,
        "temperature": temperature,
        "draft_kv_reuse": reuse,
    }
    draft.set_inference_optimizations(static_kv=True)
    expected = _run(target, draft, inputs, **kwargs)
    draft.set_inference_optimizations(static_kv=True, reduce_host_sync=True)
    original = draft.propose

    def verify_positions(*args, **params):
        assert params["contiguous_positions"]
        return original(*args, **params)

    monkeypatch.setattr(draft, "propose", verify_positions)
    actual = _run(target, draft, inputs, **kwargs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_sampled_decision_reads_validity_acceptance_and_eos_together(monkeypatch):
    reads = []
    tolist = torch.Tensor.tolist

    def record(tensor):
        reads.append(tensor.numel())
        return tolist(tensor)

    monkeypatch.setattr(torch.Tensor, "tolist", record)
    result = decoding._verify_sampled(
        SimpleNamespace(use_draft_vocab=False, reduce_host_sync=True),
        torch.tensor([[1, 2, 3]]),
        torch.zeros(1, 3, 4),
        torch.zeros(1, 4, 4),
        1.0,
        [2],
        defer_statistics=True,
    )
    assert result[:3] == (2, True, None)
    assert reads == [9]


@pytest.mark.parametrize("invalid", [-torch.inf, torch.nan])
def test_bad_probability_after_accepted_stop_is_still_rejected(invalid):
    with pytest.raises(ValueError, match="positive finite q"):
        decoding._verify_sampled(
            SimpleNamespace(use_draft_vocab=False, reduce_host_sync=True),
            torch.tensor([[0, 1]]),
            torch.tensor([[[0.0, 0.0], [0.0, invalid]]]),
            torch.zeros(1, 3, 2),
            1.0,
            [0],
        )
