"""Shared LEAGLE can draft directly after each verified prefix."""

import copy

import pytest
import torch

from speculators.models.leagle.cache import SharedRolloutKV, StaticKVBuffer
from speculators_eval.eagle_cache import LEagleCachedProposer

from .test_leagle_offline_eval import make_real_models


@pytest.mark.parametrize(
    ("mode", "loops", "borrow"),
    [("full", 1, True), ("ffn", 2, True), ("full", 2, False), ("attn", 2, False)],
)
@pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_shared_kv_replaces_draft_suffix_and_isolates_loops(
    monkeypatch, mode, loops, borrow, temperature, dtype
):
    torch.manual_seed(19)
    torch.set_num_threads(1)
    _, draft = make_real_models(
        layers=2,
        loops=loops,
        loop_mode=mode,
        candidate_head=True,
        candidate_rerank=False,
    )
    draft.to(dtype)
    reference = copy.deepcopy(draft)
    reference.set_inference_optimizations(static_kv=True, reuse_rollout_buffers=True)
    draft.set_inference_optimizations(
        static_kv=True, reuse_rollout_buffers=True, shared_rollout=True
    )
    baseline = LEagleCachedProposer(reference, capacity=23)
    cached = LEagleCachedProposer(draft, capacity=23)
    states = torch.randn(1, 23, 32).to(dtype)
    tokens = torch.randint(0, 32, (1, 24))
    writes = []
    append = StaticKVBuffer.append

    def record(buffer, key, value):
        if buffer in cached.rollout_buffers:
            writes.append(key.shape[-2])
        return append(buffer, key, value)

    monkeypatch.setattr(StaticKVBuffer, "append", record)
    # First-token rejection, partial acceptance, full acceptance, short tail.
    for length, steps in [(9, 7), (10, 7), (14, 7), (22, 1)]:
        inputs = {
            "hidden_states": states[:, :length],
            "input_ids": tokens[:, : length + 1],
            "position_ids": torch.arange(length).unsqueeze(0),
            "num_tokens": steps,
            "temperature": temperature,
        }
        rng = torch.get_rng_state()
        expected = baseline(reference, **inputs)
        torch.set_rng_state(rng)
        writes.clear()
        actual = cached(draft, **inputs)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(cached.context_kv, baseline.context_kv)
        if borrow:
            assert writes == [1] * (steps * len(draft.layers))
        for owner, rollout in zip(
            draft.config.attention_layer_indices, cached.rollout_buffers, strict=True
        ):
            slot = cached.buffers[owner]
            assert slot.length == rollout.verified_length == length
            assert rollout.length == length + steps
            assert (rollout.key is slot.key) is borrow
            assert (rollout.value is slot.value) is borrow
        # Even in the fallback, separate logical depths must never alias.
        assert (
            len({id(b.key) for b in cached.rollout_buffers})
            == draft.config.attention_depth
        )


def test_shared_rollout_rejects_foreign_prefix_and_respects_capacity():
    slot = StaticKVBuffer(4)
    rollout = SharedRolloutKV(slot)
    with torch.no_grad():
        key, value = slot.append(torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4))
        with pytest.raises(ValueError, match="own verified prefix"):
            rollout.begin_round(key, value.clone())
        rollout.begin_round(key, value)
        row = torch.randn(1, 2, 1, 4)
        rollout.append_draft(key, value, row, row)
        with pytest.raises(ValueError, match="capacity"):
            rollout.append_draft(key, value, row, row)
        assert slot.length == 3
    with pytest.raises(ValueError, match="inference-only"):
        rollout.begin_round(key, value)
