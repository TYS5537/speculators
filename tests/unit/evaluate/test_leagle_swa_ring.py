"""Bounded draft KV must keep chronological order and roll back synthetic rows."""

import copy

import pytest
import torch

from speculators.models.leagle.cache import SlidingRolloutKV, SlidingWindowKV
from speculators_eval.eagle_cache import LEagleCachedProposer
from speculators_eval.leagle_decoding import generate_speculative

from .test_leagle_offline_eval import make_real_models


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(43)
    torch.set_num_threads(1)


@pytest.mark.parametrize("window", [1, 2, 4, 7, 13])
@torch.inference_mode()
def test_wrap_reject_accept_and_discard(window):
    slot = SlidingWindowKV(200, window, 7)
    rollout = SlidingRolloutKV(slot)
    real = torch.arange(200 * 3 * 4).reshape(1, 3, 200, 4)
    fake = -real - 1
    length = 0
    for count in [1, 1, 2, 1, 8, 3, 7, 2, 1, 41, 1, 4, 4, 1]:
        suffix = real[..., length : length + count, :]
        verified = slot.append(suffix, suffix + 5)
        length += count
        expected = real[..., max(0, length - window) : length, :]
        torch.testing.assert_close(verified, (expected, expected + 5))
        assert slot.key.shape[-2] == 2 * window + 7
        rollout.begin_round(*verified)
        for i in range(7):
            row = fake[..., i : i + 1, :]
            key, value = rollout.append_draft(*verified, row, row + 5)
            target = torch.cat((expected, fake[..., : i + 1, :]), -2)
            target = target[..., -window:, :]
            torch.testing.assert_close(key, target)
            torch.testing.assert_close(value, target + 5)
            assert key.transpose(1, 2).is_contiguous()
        assert slot.length == length
        assert rollout.length == length + 7
        torch.testing.assert_close(verified, (expected, expected + 5))
        with pytest.raises(ValueError, match="capacity"):
            rollout.append_draft(*verified, row, row)


def test_ring_rejects_missing_rows_and_foreign_or_stale_prefixes():
    slot = SlidingWindowKV(64, 4, 7)
    rollout = SlidingRolloutKV(slot)
    row = torch.ones(1, 2, 1, 4)
    with pytest.raises(ValueError, match="inference-only"):
        slot.append(row, row)
    with torch.no_grad():
        with pytest.raises(ValueError, match="verified suffix"):
            slot.append(row, row, verified_length=20)
        prefix = slot.append(row, row)
        with pytest.raises(ValueError, match="own verified prefix"):
            rollout.begin_round(prefix[0], prefix[1].clone())
        rollout.begin_round(*prefix)
        slot.append(row, row)
        with pytest.raises(ValueError, match="current verified prefix"):
            rollout.append_draft(*prefix, row, row)
        with pytest.raises(ValueError, match="dtype"):
            slot.append(row.half(), row.half())


def _models(windows, **options):
    target, draft = make_real_models(
        layers=len(windows), candidate_head=True, candidate_rerank=False, **options
    )
    for layer, window in zip(draft.layers, windows, strict=True):
        layer.self_attn.sliding_window = window
    reference = copy.deepcopy(draft)
    draft.set_inference_optimizations(swa_ring_kv=True)
    return target, reference, draft


@pytest.mark.parametrize("windows", [(1,), (3,), (5, 8), (4, None), (None,)])
@pytest.mark.parametrize("temperature", [0.0, 1.0])
@torch.inference_mode()
def test_ring_matches_masked_attention_across_rounds(windows, temperature):
    _, reference, draft = _models(windows)
    baseline = LEagleCachedProposer(reference, capacity=64)
    cached = LEagleCachedProposer(draft, capacity=64, max_draft_tokens=7)
    states, tokens = torch.randn(1, 64, 32), torch.randint(0, 32, (1, 65))
    projected = []
    addresses = []
    with draft.fc.register_forward_pre_hook(
        lambda _, args: projected.append(args[0].shape[1])
    ):
        for length, steps in [(36, 7), (37, 7), (41, 7), (49, 7), (50, 2)]:
            inputs = {
                "hidden_states": states[:, :length],
                "input_ids": tokens[:, : length + 1],
                "position_ids": torch.arange(length).unsqueeze(0),
                "num_tokens": steps,
                "contiguous_positions": True,
                "temperature": temperature,
            }
            rng = torch.get_rng_state()
            expected = baseline(reference, **inputs)
            torch.set_rng_state(rng)
            result = cached(draft, **inputs)
            torch.testing.assert_close(result, expected)
            addresses.append(tuple(slot.key.data_ptr() for slot in cached.buffers))
            for i, window in enumerate(windows):
                width = window or length
                visible = tuple(x[..., -width:, :] for x in baseline.context_kv[i])
                torch.testing.assert_close(cached.context_kv[i], visible)
                slot = cached.buffers[i]
                assert slot.length == length
                assert isinstance(slot, SlidingWindowKV) == bool(window)
                assert cached.rollout_buffers[i].length == length + steps
    assert len(set(addresses)) == 1
    assert projected[0] == (max(windows) if all(windows) else 36)


@pytest.mark.parametrize("temperature", [0.0, 0.7])
def test_ring_native_generation(temperature):
    target, reference, draft = _models((3,))
    inputs = torch.randint(0, 32, (1, 21))
    options = {"temperature": temperature, "max_new_tokens": 23, "spec_tokens": 7}
    rng = torch.get_rng_state()
    expected = generate_speculative(target, reference, inputs, **options)
    torch.set_rng_state(rng)
    actual = generate_speculative(target, draft, inputs, **options)
    torch.testing.assert_close(vars(actual), vars(expected))


@torch.inference_mode()
def test_short_request_keeps_smaller_linear_storage():
    _, reference, draft = _models((8,))
    cached = LEagleCachedProposer(draft, capacity=18, max_draft_tokens=7)
    states = torch.randn(1, 11, 32)
    tokens = torch.randint(0, 32, (1, 12))
    actual = cached(
        draft,
        hidden_states=states,
        input_ids=tokens,
        position_ids=torch.arange(11).unsqueeze(0),
        num_tokens=7,
        contiguous_positions=True,
    )
    torch.testing.assert_close(actual, reference.propose(states, tokens[:, -1:]))
    assert not isinstance(cached.buffers[0], SlidingWindowKV)
    assert cached.buffers[0].key.shape[-2] == 18


@pytest.mark.parametrize("options", [{"loops": 2}, {"leagle_block_size": 3}, {}])
@torch.inference_mode()
def test_irregular_positions_rebuild_full_prefix_and_unsupported_cases(options):
    _, reference, draft = _models((4,), **options)
    cached = LEagleCachedProposer(draft, capacity=40)
    states = torch.randn(1, 30, 32)
    tokens = torch.randint(0, 32, (1, 31))
    for length, steps, contiguous in [(20, 2, True), (21, 7, True), (25, 2, False)]:
        positions = torch.arange(length).unsqueeze(0)
        if not contiguous:
            positions[:, -4] = 38
        actual = cached(
            draft,
            hidden_states=states[:, :length],
            input_ids=tokens[:, : length + 1],
            position_ids=positions,
            num_tokens=steps,
            contiguous_positions=contiguous,
        )
        expected = reference.propose(
            states[:, :length],
            tokens[:, length : length + 1],
            position_ids=positions,
            num_tokens=steps,
        )
        torch.testing.assert_close(actual, expected)
        assert isinstance(cached.buffers[0], SlidingWindowKV) == (
            contiguous and not options
        )
