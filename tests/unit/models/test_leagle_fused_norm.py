"""Residual streams and RMSNorm fusion during LEAGLE rollout."""

from unittest.mock import patch

import pytest
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from speculators.models.leagle import fused_norm

from .test_leagle import batch, make_model


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(42)
    torch.set_num_threads(1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("norm_output", [True, False])
@pytest.mark.parametrize("loop_mode", ["full", "attn", "ffn"])
@torch.no_grad()
def test_seven_token_rollout_uses_correct_norm_and_feedback(
    monkeypatch, dtype, norm_output, loop_mode
):
    draft = (
        make_model(
            layers=1,
            loops=2,
            attention="sdpa",
            loop_mode=loop_mode,
            candidate_head=True,
            candidate_rerank=False,
        )
        .to(dtype)
        .eval()
    )
    draft.config.norm_output = norm_output
    post = draft.layers[0].post_attention_layernorm
    post.variance_epsilon = 0.01
    draft.norm.variance_epsilon = 0.1
    post.weight.uniform_(0.5, 1.5)
    draft.norm.weight.uniform_(0.5, 1.5)
    inputs = batch()
    args = inputs["hidden_states"].to(dtype), inputs["input_ids"][:, -1:]
    draft.set_inference_optimizations(shared_rollout=True, fused_ffn=True)
    expected = draft.propose(*args, num_tokens=7)
    calls = []

    def add_rms(x, update, weight, epsilon):
        calls.append((weight.data_ptr(), epsilon))
        raw = x + update
        rstd = torch.rsqrt(raw.float().square().mean(-1, keepdim=True) + epsilon)
        return weight * (raw.float() * rstd).to(raw.dtype), rstd, raw

    monkeypatch.setattr(fused_norm, "_add_rms_op", lambda _device: add_rms)
    draft.set_inference_optimizations(
        shared_rollout=True, fused_ffn=True, fused_add_rms_norm=True
    )
    actual = draft.propose(*args, num_tokens=7)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    norms = [post, post, draft.norm] if loop_mode == "full" else [post]
    assert calls == [(n.weight.data_ptr(), n.variance_epsilon) for n in norms] * 7
    draft.set_inference_optimizations()
    assert not draft.layers[0].fused_add_rms_norm


def test_training_and_grad_enabled_eval_skip_inference_fusion():
    draft = make_model(layers=1).eval()
    layer = draft.layers[0]
    hidden = torch.randn(1, 2, 16, requires_grad=True)
    context = torch.randn(1, 4, 16, requires_grad=True)
    rope = draft.rotary_emb(hidden, torch.arange(6).unsqueeze(0))
    args = context, hidden, rope, None
    reference = layer(*args, return_context_kv=True, checkpoint_mlp=True)
    normalized = draft.norm(reference[0])
    parameters = (
        hidden,
        context,
        layer.post_attention_layernorm.weight,
        draft.norm.weight,
    )
    gradients = torch.autograd.grad(normalized.sum(), parameters)
    draft.set_inference_optimizations(fused_add_rms_norm=True)
    with patch.object(fused_norm, "_add_rms_op") as kernel:
        result = layer(
            *args, return_context_kv=True, checkpoint_mlp=True, output_norm=draft.norm
        )
        torch.testing.assert_close(result, (*reference, normalized))
        torch.testing.assert_close(
            torch.autograd.grad(result[-1].sum(), parameters), gradients
        )
        draft.train()
        assert not layer.fused_add_rms_norm
        with torch.no_grad():
            result = layer(*args, return_context_kv=True)
            torch.testing.assert_close(result, reference)
        kernel.assert_not_called()
        draft.eval()
        assert layer.fused_add_rms_norm


@torch.no_grad()
def test_missing_kernel_and_mixed_dtypes_use_native_norm():
    norm = Qwen3RMSNorm(16)
    hidden = torch.randn(1, 1, 16)
    update = torch.randn_like(hidden)
    expected = hidden + update, norm(hidden + update)
    torch.testing.assert_close(fused_norm.add_rms_norm(hidden, update, norm), expected)
    with patch.object(fused_norm, "_add_rms_op") as lookup:
        lookup.return_value.side_effect = NotImplementedError
        actual = fused_norm.add_rms_norm(hidden, update, norm)
        torch.testing.assert_close(actual, expected)
        hidden = hidden.bfloat16()
        actual = fused_norm.add_rms_norm(hidden, update, norm)
        torch.testing.assert_close(actual, (hidden + update, norm(hidden + update)))
        lookup.return_value.assert_called_once()


@torch.inference_mode()
def test_ascend_add_rms_norm_matches_unfused_bfloat16():
    npu = getattr(torch, "npu", None)
    op = getattr(torch.ops.npu, "npu_add_rms_norm", None)
    if npu is None or not npu.is_available() or op is None:
        pytest.skip("requires Ascend with npu_add_rms_norm")
    norm = Qwen3RMSNorm(2560).to("npu", dtype=torch.bfloat16)
    hidden = torch.randn(1, 1, 2560, device="npu", dtype=torch.bfloat16)
    update = torch.randn_like(hidden)
    with patch.object(torch.ops.npu, "npu_add_rms_norm", wraps=op) as kernel:
        raw, normalized = fused_norm.add_rms_norm(hidden, update, norm)
    kernel.assert_called_once()
    torch.testing.assert_close(raw, hidden + update)
    torch.testing.assert_close(normalized, norm(hidden + update), atol=0.02, rtol=0.02)
