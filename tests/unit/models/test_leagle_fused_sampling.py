"""Temperature-one shortcut and proposal sampling from stored FP32 probabilities."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from speculators.models.leagle import fused_sampling
from speculators.models.leagle.proposal_probs import DraftProbabilities
from speculators.models.leagle.sparse_candidates import SparseCandidateLogits
from speculators.proposals.sampling import logits_to_probs, sample_from_logits


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(53)
    torch.set_num_threads(1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_unit_temperature_skips_explicit_centering(dtype):
    x = torch.randn(1, 2, 151936, dtype=dtype)
    x[..., ::4] = -torch.inf
    expected = logits_to_probs(x, 1.0)
    torch.manual_seed(73)
    expected_ids = sample_from_logits(x, 1.0)
    torch.manual_seed(73)
    out = torch.empty_like(expected)
    with patch.object(torch.Tensor, "amax", side_effect=AssertionError("extra amax")):
        assert logits_to_probs(x, 1.0, fast_temp_one=True, out=out) is out
        ids = sample_from_logits(x, 1.0, fast_temp_one=True)
    assert out.dtype == torch.float32
    assert torch.equal(out, expected)
    assert torch.equal(ids, expected_ids)


@pytest.mark.parametrize("temperature", [0, 1e-30, 0.7, 1.0001, 2])
def test_fast_path_only_changes_unit_temperature(temperature):
    x = torch.tensor([[[1e20, 1e20, -1e20]]])
    reference = logits_to_probs(x, temperature)
    actual = logits_to_probs(x, temperature, fast_temp_one=True)
    assert torch.equal(actual, reference)
    assert torch.isfinite(actual).all()


def _allocate(sparse):
    draft = SimpleNamespace(
        sparse_candidates=sparse,
        candidate_top_k=3,
        draft_vocab_size=8,
        config=SimpleNamespace(target_vocab_size=16),
        fast_temp_one=True,
        fused_sampling=True,
    )
    return DraftProbabilities.allocate(draft, 7, "cpu")


@pytest.mark.parametrize("width", [1, 3])
def test_cpu_fallback_and_short_tail(width):
    buffer = _allocate(False)
    scores = torch.randn(1, width, 8)
    torch.manual_seed(12)
    expected = sample_from_logits(scores, 1.0)
    rng = torch.get_rng_state()
    torch.manual_seed(12)
    actual = buffer.sample(scores, 1.0, 0, lambda ids: ids * 2)
    tail = buffer.prefix(width)
    assert torch.equal(actual, expected * 2)
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(tail.values, logits_to_probs(scores, 1.0))
    assert tail.fast_temp_one
    assert tail.fused_sampling


def test_sparse_fused_sampler_reuses_q_and_maps_token_ids(monkeypatch):
    buffer = _allocate(True)
    scores = torch.tensor([[[2.0, -1.0, 1.0]]])
    logits = SparseCandidateLogits(torch.tensor([[[2, 3, 5]]]), scores, 8)
    expected = logits_to_probs(scores, 0.7)

    def launch(x, temp, out):
        assert x is scores
        assert temp == 0.7
        assert out.data_ptr() == buffer.values[:, 2].data_ptr()
        out.copy_(expected)
        return torch.tensor([[1]])

    monkeypatch.setattr(fused_sampling, "_can_fuse", lambda *_: True)
    monkeypatch.setattr(fused_sampling, "_sample", launch)
    with patch.object(torch, "multinomial", side_effect=AssertionError("double draw")):
        sampled = buffer.sample(logits, 0.7, 2, lambda ids: ids * 2)
    assert sampled.item() == 6
    assert torch.equal(buffer.indices[:, 2:3], logits.indices * 2)
    assert torch.equal(buffer.values[:, 2:3], expected)


def test_failed_launch_falls_back_once_and_oom_is_not_hidden(monkeypatch):
    monkeypatch.setattr(fused_sampling, "_failed", set())
    monkeypatch.setattr(fused_sampling, "_can_fuse", lambda *_: True)
    buffer = _allocate(False)
    scores = torch.randn(1, 1, 8)
    with patch.object(fused_sampling, "_sample") as kernel:
        kernel.side_effect = torch.OutOfMemoryError()
        with pytest.raises(torch.OutOfMemoryError):
            buffer.sample(scores, 0.8, 0, lambda ids: ids)
        kernel.side_effect = RuntimeError("unavailable")
        for step in (0, 1):
            buffer.sample(scores, 0.8, step, lambda ids: ids)
            assert torch.equal(
                buffer.values[:, step : step + 1], logits_to_probs(scores, 0.8)
            )
        assert kernel.call_count == 2


@pytest.mark.parametrize("temperature", [0.7, 1.0])
@pytest.mark.parametrize("width", [37, 151936])
@torch.inference_mode()
def test_triton_matches_softmax_and_exponential_race(width, temperature):
    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cuda"
    if fused_sampling.triton is None or not getattr(torch, device).is_available():
        pytest.skip("requires CUDA or NPU with Triton")
    scores = torch.randn(1, 1, width, device=device, dtype=torch.bfloat16)
    if width > 2048:
        scores[..., :2048] = -torch.inf
    scores[..., ::5] = -torch.inf
    q = torch.empty_like(scores, dtype=torch.float32)
    torch.manual_seed(91)
    noise = torch.empty_like(q).exponential_()
    torch.manual_seed(91)
    ids = fused_sampling.fused_sample(scores, temperature, q)
    assert ids is not None
    # Long FP32 softmax rows can differ slightly across reduction orders.
    reference = (scores.cpu().double() / temperature).softmax(-1).float()
    torch.testing.assert_close(q.cpu(), reference, atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(q.sum(), q.new_tensor(1.0))
    assert torch.equal(ids, (q / noise).argmax(-1))
