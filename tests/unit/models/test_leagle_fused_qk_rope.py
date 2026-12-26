"""Packed shared-decoder Q/K normalization and rotation."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from speculators.models.dflash.model_definitions import apply_rotary_pos_emb
from speculators.models.leagle import fused_qk_rope as fusion

from .test_leagle import batch, make_model


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(83)
    torch.set_num_threads(1)


def _sample(dtype, device="cpu"):
    q_norm = Qwen3RMSNorm(128, eps=1e-6).to(device, dtype)
    k_norm = Qwen3RMSNorm(128, eps=0.05).to(device, dtype)
    q_norm.weight.uniform_(0.1, 1.5)
    k_norm.weight.uniform_(-1.0, 0.1)
    packed = torch.randn(48, 128, device=device, dtype=dtype)
    packed[0].zero_()
    # Different values in each half also check the rotation's indexing.
    phase = torch.randn(1, 1, 128, device=device).to(dtype)
    return packed[:40], 32, q_norm, k_norm, phase.cos(), phase.sin()


def _reference(qk, nq, q_norm, k_norm, cos, sin):
    query = q_norm(qk[:nq])[None, :, None, :]
    key = k_norm(qk[nq:])[None, :, None, :]
    return apply_rotary_pos_emb(query, key, cos, sin)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_batched_fallback_keeps_per_projection_weights_and_eps(dtype):
    args = _sample(dtype)
    before = args[0].clone()
    torch.testing.assert_close(
        fusion.fused_qk_rope(*args), _reference(*args), rtol=0, atol=0
    )
    assert torch.equal(before, args[0])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_rollout_fuses_every_draft_token_and_leaves_context_alone(dtype):
    draft = (
        make_model(
            layers=1,
            loops=1,
            attention="sdpa",
            candidate_head=True,
            candidate_rerank=False,
        )
        .to(dtype)
        .eval()
    )
    attn = draft.layers[0].self_attn
    attn.q_norm.weight.uniform_(0.5, 1.5)
    attn.k_norm.weight.uniform_(-1, 0.5)
    inputs = batch()
    args = inputs["hidden_states"].to(dtype), inputs["input_ids"][:, -1:]
    draft.set_inference_optimizations(shared_rollout=True)
    expected = draft.propose(*args, num_tokens=7)
    draft.set_inference_optimizations(fused_qk_rope=True)
    with (
        patch.object(fusion, "fused_qk_rope", wraps=fusion.fused_qk_rope) as fused,
        patch.object(attn.k_norm, "forward", wraps=attn.k_norm.forward) as k_norm,
    ):
        actual = draft.propose(*args, num_tokens=7)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert fused.call_count == 7
    k_norm.assert_called_once()
    draft.train()
    assert not attn.fused_qk_rope
    draft.eval()
    assert attn.fused_qk_rope
    draft.set_inference_optimizations()
    assert not attn.fused_qk_rope


def test_multi_token_and_grad_enabled_cache_paths_keep_reference_attention():
    draft = make_model(layers=1, loops=1).eval()
    attn = draft.layers[0].self_attn
    hidden = torch.randn(1, 5, 16, requires_grad=True)
    prefix = hidden[:, :3]
    cos, sin = draft.rotary_emb(hidden, torch.arange(5)[None])
    args = hidden[:, 3:], prefix, (cos, sin), None
    with torch.no_grad():
        context = attn.project_context(prefix, (cos[:, :3], sin[:, :3]))
        expected = attn(*args, context_kv=context)[0]
    draft.set_inference_optimizations(fused_qk_rope=True)
    with patch.object(fusion, "fused_qk_rope") as fused:
        with torch.no_grad():
            actual = attn(*args, context_kv=context)[0]
        torch.testing.assert_close(actual, expected)
        context = attn.project_context(prefix, (cos[:, :3], sin[:, :3]))
        token = attn(
            hidden[:, -1:],
            prefix,
            (cos, sin),
            None,
            context_kv=context,
            return_context_kv=True,
        )[0]
        token.sum().backward()
        assert attn.q_norm.weight.grad is not None
        assert attn.k_norm.weight.grad is not None
        fused.assert_not_called()


@torch.inference_mode()
def test_kernel_dispatch_and_compilation_failure_fallback(monkeypatch):
    args = _sample(torch.float32)
    expected = _reference(*args)
    monkeypatch.setattr(fusion, "_failed", set())
    monkeypatch.setattr(fusion, "_can_fuse", lambda *_: True)

    def launch(qk, qw, kw, cos, sin, out, qe, ke, nq, half):
        assert (nq, half) == (32, 64)
        out.copy_(fusion._batched(qk, nq, qw, kw, cos, sin, qe, ke))

    with patch.object(fusion, "_kernel") as kernel:
        run = kernel.__getitem__.return_value
        run.side_effect = launch
        torch.testing.assert_close(fusion.fused_qk_rope(*args), expected)
        kernel.__getitem__.assert_called_once_with((40,))
        run.side_effect = RuntimeError("unavailable backend")
        for _ in range(2):
            torch.testing.assert_close(fusion.fused_qk_rope(*args), expected)
        # Failure is remembered for this specialization.
        assert run.call_count == 2


def test_missing_triton_warns_once_per_accelerator(monkeypatch, caplog):
    monkeypatch.setattr(fusion, "triton", None)
    fusion._warn_missing_triton.cache_clear()
    for device in ("cpu", "npu", "cuda"):
        qk = SimpleNamespace(device=SimpleNamespace(type=device))
        for _ in range(2):
            assert not fusion._can_fuse(qk, None, None, None, None)
    fusion._warn_missing_triton.cache_clear()
    assert len(caplog.messages) == 2
    assert "triton-ascend" in caplog.messages[0]
    assert "cuda" in caplog.messages[1]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_triton_fused_qk_rope(dtype):
    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cuda"
    if fusion.triton is None or not getattr(torch, device).is_available():
        pytest.skip("requires CUDA or NPU with Triton")
    args = _sample(dtype, device)
    with patch.object(
        fusion, "_batched", side_effect=AssertionError("unexpected fallback")
    ):
        actual = fusion.fused_qk_rope(*args)
    tol = 0.02 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(actual, _reference(*args), atol=tol, rtol=tol)
