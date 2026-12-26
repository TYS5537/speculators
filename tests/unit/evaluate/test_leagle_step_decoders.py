"""LEAGLE independent decoder checkpoints and request-local prefix caches."""

import copy
import json
from contextlib import ExitStack
from pathlib import Path

import pytest
import torch

from speculators.models.leagle.cache import StaticKVBuffer
from speculators.models.leagle.candidate_head import LowRankCandidateHead
from speculators_eval import leagle
from speculators_eval.eagle_cache import LEagleCachedProposer
from speculators_eval.leagle_decoding import check_greedy_output, generate_speculative

from .test_leagle_offline_eval import make_real_models, save_fixture


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(42)
    torch.set_num_threads(1)


@pytest.mark.parametrize("loop_mode", ["full", "attn", "ffn"])
@pytest.mark.parametrize("independent_fusion", [False, True])
@pytest.mark.parametrize(
    ("static", "reuse", "inplace"),
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ],
)
@torch.inference_mode()
def test_step_decoder_prefixes_match_recomputed_logits(
    loop_mode, independent_fusion, static, reuse, inplace
):
    _, reference = make_real_models(
        layers=2,
        loops=2,
        loop_mode=loop_mode,
        num_step_decoders=3,
        independent_fusion=independent_fusion,
    )
    # Newly grown fusion modules start as copies. Simulate diverged weights so
    # accidentally using the first or final step's features changes the logits.
    for step, fusion in enumerate(reference.step_fusions, start=1):
        fusion.fc.weight.copy_(reference.fc.weight.roll(step, dims=0))
        fusion.hidden_norm.weight[step] *= 2
    draft = copy.deepcopy(reference)
    draft.set_inference_optimizations(
        static_kv=static, reuse_rollout_buffers=reuse, inplace_step_kv=inplace
    )
    cached = LEagleCachedProposer(draft, capacity=24)
    hidden = torch.randn(1, 12, 32)
    tokens = torch.randint(0, 32, (1, 13))
    for length, steps in [(3, 3), (4, 1), (6, 2), (9, 3)]:
        prefix = hidden[:, :length]
        positions = torch.arange(length).unsqueeze(0)
        expected = reference.propose(
            prefix, tokens[:, length : length + 1], num_tokens=steps
        )
        actual = cached(
            draft,
            hidden_states=prefix,
            input_ids=tokens[:, : length + 1],
            position_ids=positions,
            num_tokens=steps,
        )
        torch.testing.assert_close(actual, expected)
        assert len(cached.context_kv) == 6
        if reuse:
            assert len(cached.rollout_buffers) == draft.config.attention_depth
            for layer, buffer in zip(
                draft.config.attention_layer_indices,
                cached.rollout_buffers,
                strict=True,
            ):
                # The final step owns the verified prefix; all previous steps
                # contribute to the synthetic suffix at this logical depth.
                key, value = cached.context_kv[(steps - 1) * len(draft.layers) + layer]
                assert buffer.length == length + steps
                torch.testing.assert_close(buffer.key[..., :length, :], key)
                torch.testing.assert_close(buffer.value[..., :length, :], value)


@pytest.mark.parametrize("window", [None, 5])
@torch.inference_mode()
def test_seven_steps_only_append_verified_rows(monkeypatch, window):
    _, draft = make_real_models(
        num_step_decoders=7,
        independent_fusion=True,
        independent_heads=True,
        candidate_head=True,
        candidate_rerank=False,
    )
    for layer in draft.iter_context_layers():
        layer.self_attn.sliding_window = window
        layer.self_attn.k_proj.weight.normal_(std=0.1)
        layer.self_attn.v_proj.weight.normal_(std=0.1)
    reference = copy.deepcopy(draft)
    reference.set_inference_optimizations(static_kv=True, reuse_rollout_buffers=True)
    draft.set_inference_optimizations(inplace_step_kv=True)
    assert draft.static_kv
    assert draft.reuse_rollout_buffers
    cached = LEagleCachedProposer(draft, capacity=24)
    baseline = LEagleCachedProposer(reference, capacity=24)
    hidden = torch.randn(1, 24, 32)
    tokens = torch.randint(0, 32, (1, 25))
    appended = []
    append = StaticKVBuffer.append

    def record(buffer, key, value):
        appended.append(key.shape[-2])
        return append(buffer, key, value)

    for length, steps in [(10, 7), (11, 3), (16, 7), (23, 1)]:
        inputs = {
            "hidden_states": hidden[:, :length],
            "input_ids": tokens[:, : length + 1],
            "position_ids": torch.arange(length).unsqueeze(0),
            "num_tokens": steps,
        }
        expected = baseline(reference, **inputs)
        previous = cached.length
        appended.clear()
        with monkeypatch.context() as patch:
            patch.setattr(StaticKVBuffer, "append", record)
            actual = cached(draft, **inputs)
        assert appended == [length - previous] * 7
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            cached.context_kv, baseline.context_kv, rtol=0, atol=0
        )
        assert all(buf.length == length for buf in cached.buffers)
        rollout = cached.rollout_buffers[0]
        slot = cached.buffers[steps - 1]
        assert rollout.key.data_ptr() == slot.key.data_ptr()
        assert rollout.value.data_ptr() == slot.value.data_ptr()


def test_inplace_kv_requires_independent_cached_proposals():
    _, shared = make_real_models()
    with pytest.raises(ValueError, match="independent decoders"):
        shared.set_inference_optimizations(inplace_step_kv=True)
    target, draft = make_real_models(num_step_decoders=2)
    draft.set_inference_optimizations(inplace_step_kv=True)
    with pytest.raises(ValueError, match="native cached"):
        generate_speculative(target, draft, torch.tensor([[1]]), draft_kv_reuse=False)


@pytest.mark.parametrize(("steps", "name"), [(None, "LEAGLE"), (1, "DAL"), (7, "DAL")])
def test_draft_variant_depends_only_on_decoder_layout(steps, name):
    _, draft = make_real_models(num_step_decoders=steps)
    assert draft.config.draft_variant == name
    config = draft.config.to_dict()
    assert config["speculators_model_type"] == "leagle"
    assert "draft_variant" not in config


@pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("stop_ids", [[], [31]])
def test_independent_inference_switches_together(temperature, dtype, stop_ids):
    target, draft = make_real_models(
        num_step_decoders=7,
        independent_fusion=True,
        independent_heads=True,
        candidate_head=True,
        candidate_rerank=False,
        reduced=False,
    )
    target, draft = target.to(dtype), draft.to(dtype)
    inputs = torch.tensor([[5, 9, 2]])
    options = {
        "temperature": temperature,
        "max_new_tokens": 19,
        "stop_token_ids": stop_ids,
    }
    torch.manual_seed(94)
    expected = generate_speculative(target, draft, inputs, **options)
    expected_rng = torch.get_rng_state()
    draft.set_inference_optimizations(
        inplace_step_kv=True, fused_ffn=True, reduce_host_sync=True
    )
    torch.manual_seed(94)
    actual = generate_speculative(target, draft, inputs, **options)
    torch.testing.assert_close(vars(actual), vars(expected))
    assert torch.equal(torch.get_rng_state(), expected_rng)
    if not stop_ids:
        assert 7 in actual.proposal_lengths
        assert len(actual.proposal_lengths) > 1
    draft.set_inference_optimizations()
    assert not draft.static_kv
    assert not draft.inplace_step_kv
    assert not draft.reuse_rollout_buffers
    assert not draft.reduce_host_sync
    assert not draft.fused_ffn


@pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize(
    ("independent_fusion", "independent_heads"),
    [(False, False), (True, False), (True, True)],
)
def test_default_horizon_and_rejection_rollback(
    temperature, independent_fusion, independent_heads
):
    target, draft = make_real_models(
        num_step_decoders=3,
        independent_fusion=independent_fusion,
        independent_heads=independent_heads,
        candidate_head=independent_heads,
        candidate_rerank=not independent_heads,
    )
    inputs = torch.tensor([[5, 9, 2]])
    options = {"max_new_tokens": 15, "temperature": temperature}
    torch.manual_seed(53)
    reference = generate_speculative(
        target, draft, inputs, **options, draft_kv_reuse=False
    )
    draft.set_inference_optimizations(static_kv=True, reuse_rollout_buffers=True)
    torch.manual_seed(53)
    actual = generate_speculative(target, draft, inputs, **options)
    torch.testing.assert_close(actual.output_ids, reference.output_ids)
    assert max(actual.proposal_lengths) == 3
    assert actual.accepted_draft_lengths == reference.accepted_draft_lengths
    if temperature == 0:
        check_greedy_output(target, inputs, actual, 15, [])
    with pytest.raises(ValueError, match="trained step decoders"):
        generate_speculative(target, draft, inputs, spec_tokens=4, max_new_tokens=2)


@pytest.mark.parametrize(
    ("static", "reuse"), [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("independent_heads", [False, True])
@torch.inference_mode()
def test_cached_proposals_use_the_trained_head_for_each_position(
    static, reuse, independent_heads
):
    _, draft = make_real_models(
        num_step_decoders=3,
        independent_fusion=True,
        independent_heads=independent_heads,
        candidate_head=True,
        candidate_rerank=False,
    )
    heads = [draft.candidate_head, *draft.step_heads]
    for head in heads:
        # Separate the copied factors so a repeated first head cannot pass.
        head.down_proj.weight.normal_(std=0.2)
        head.up_proj.weight.normal_(std=0.2)
    reference = copy.deepcopy(draft)
    draft.set_inference_optimizations(static_kv=static, reuse_rollout_buffers=reuse)
    cached = LEagleCachedProposer(draft, capacity=16)
    hidden = torch.randn(1, 7, 32)
    tokens = torch.randint(0, 32, (1, 8))
    calls = []
    with ExitStack() as hooks:
        for index, head in enumerate(heads):
            hooks.enter_context(
                head.down_proj.register_forward_pre_hook(
                    lambda _module, args, index=index: calls.append((index, args[0]))
                )
            )
        for length, steps in [(3, 3), (4, 1), (6, 2)]:
            calls.clear()
            prefix = hidden[:, :length]
            ids, scores = cached(
                draft,
                hidden_states=prefix,
                input_ids=tokens[:, : length + 1],
                position_ids=torch.arange(length).unsqueeze(0),
                num_tokens=steps,
            )
            expected = reference.propose(
                prefix, tokens[:, length : length + 1], num_tokens=steps
            )
            torch.testing.assert_close((ids, scores), expected)
            assert len(calls) == steps
            for step, (index, state) in enumerate(calls):
                assert index == (step if independent_heads else 0)
                head = heads[index]
                expected_scores = (
                    state @ head.down_proj.weight.T @ head.up_proj.weight.T
                )
                torch.testing.assert_close(scores[:, step : step + 1], expected_scores)
            # The toy checkpoint maps each draft token to the corresponding even ID.
            torch.testing.assert_close(ids, 2 * scores.argmax(-1))


@pytest.mark.parametrize("override", ["dense", "svd"])
def test_eval_inference_override_bypasses_all_independent_heads(
    tmp_path, monkeypatch, override
):
    args = save_fixture(
        tmp_path, num_step_decoders=3, independent_fusion=True, independent_heads=True
    )
    if override == "dense":
        args.candidate_head = False
    else:
        args.candidate_svd_rank = 4
        args.candidate_top_k = 2

    def unused(*args, **kwargs):
        pytest.fail("Runtime override must bypass the checkpoint's trained heads")

    monkeypatch.setattr(LowRankCandidateHead, "coarse_logits", unused)
    leagle.run(args, entrypoint=Path("scripts/evaluate/leagle_offline_eval.py"))
    metadata = json.loads((args.output_dir / "eval_config.json").read_text())
    assert metadata["independent_heads"] is True
    assert metadata["candidate_head"]["independent_heads"] is False
    assert metadata["candidate_head"]["enabled"] is (override == "svd")


@pytest.mark.parametrize(
    ("decoders", "independent_fusion"), [(None, False), (3, False), (3, True)]
)
def test_project_verified_suffix_once_per_fusion(
    monkeypatch, decoders, independent_fusion
):
    _, draft = make_real_models(
        layers=2, num_step_decoders=decoders, independent_fusion=independent_fusion
    )
    cached = LEagleCachedProposer(draft, max_draft_tokens=2)
    calls = []
    project = draft.project_context

    def record(states, step=0):
        calls.append((step, states.shape[1]))
        return project(states, step=step)

    monkeypatch.setattr(draft, "project_context", record)
    hidden = torch.randn(1, 5, 32)
    tokens = torch.randint(0, 32, (1, 6))
    for length in (3, 5):
        cached(
            draft,
            hidden_states=hidden[:, :length],
            input_ids=tokens[:, : length + 1],
            position_ids=torch.arange(length).unsqueeze(0),
            num_tokens=2,
        )
    steps = range(2 if independent_fusion else 1)
    assert calls == [(step, count) for count in (3, 2) for step in steps]


@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("independent_fusion", [False, True])
@pytest.mark.parametrize(("spec_tokens", "max_new_tokens"), [(2, 12), (None, 4)])
def test_shorter_requests_skip_unused_prefix_projections(
    monkeypatch, static, independent_fusion, spec_tokens, max_new_tokens
):
    target, draft = make_real_models(
        layers=2, num_step_decoders=3, independent_fusion=independent_fusion
    )
    draft.set_inference_optimizations(static_kv=static, reuse_rollout_buffers=static)

    def unused(*args, **kwargs):
        pytest.fail("A two-token request must skip the third decoder")

    for layer in draft.step_decoders[-1]:
        monkeypatch.setattr(layer.self_attn, "project_context", unused)
    inputs = torch.tensor([[5, 9, 2]])
    response = generate_speculative(
        target, draft, inputs, spec_tokens=spec_tokens, max_new_tokens=max_new_tokens
    )
    assert max(response.proposal_lengths) == 2
    check_greedy_output(target, inputs, response, max_new_tokens, [])


@pytest.mark.parametrize(("requested", "expected"), [(None, 3), (2, 2)])
@pytest.mark.parametrize("independent_fusion", [False, True])
def test_offline_eval_uses_checkpoint_horizon_and_metadata(
    tmp_path, requested, expected, independent_fusion
):
    args = save_fixture(
        tmp_path, num_step_decoders=3, independent_fusion=independent_fusion
    )
    args.spec_tokens = requested
    leagle.run(args, entrypoint=Path("scripts/evaluate/leagle_offline_eval.py"))
    metadata = json.loads((args.output_dir / "eval_config.json").read_text())
    assert metadata["spec_tokens"] == expected
    assert metadata["independent_decoders"] is True
    assert metadata["independent_fusion"] is independent_fusion
    assert metadata["num_step_decoders"] == 3
    assert metadata["physical_layers"] == 6
    assert metadata["attention_depth"] == 6


def test_parent_rejects_longer_horizon_before_dispatch(tmp_path):
    args = save_fixture(tmp_path, num_step_decoders=1)
    args.spec_tokens = 2
    args.ascend_devices = "0,1"
    args.device = "npu:0"
    with pytest.raises(ValueError, match="trained step decoders"):
        leagle.run(args, entrypoint=Path("scripts/evaluate/leagle_offline_eval.py"))
