"""Packed shared-LEAGLE attention keeps separate training and checkpoint tensors."""

import copy
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file
from torch.nn import functional

from speculators.models.leagle import LEagleDraftModel

from .test_leagle import make_model


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(81)
    torch.set_num_threads(1)


def _draft(bias):
    config = make_model(layers=1, loops=1, attention="sdpa").config
    config.transformer_layer_config.attention_bias = bias
    draft = LEagleDraftModel(config).eval()
    if bias:
        attn = draft.layers[0].self_attn
        with torch.no_grad():
            for proj in (attn.q_proj, attn.k_proj, attn.v_proj):
                proj.bias.normal_()
    return draft


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_one_verified_kv_and_one_qkv_per_draft_token(bias, dtype):
    draft = _draft(bias).to(dtype)
    attn = draft.layers[0].self_attn
    hidden = torch.randn(1, 11, 16, dtype=dtype)
    prefix = hidden[:, :4]
    cos, sin = draft.rotary_emb(hidden, torch.arange(11)[None])

    def rollout():
        context = attn.project_context(prefix, (cos[:, :4], sin[:, :4]))
        outputs, cache = [], None
        for pos in range(4, 11):
            rope = (cos[:, pos : pos + 1], sin[:, pos : pos + 1])
            output, cache = attn(
                hidden[:, pos : pos + 1], prefix, rope, None, cache, context
            )
            outputs.append(output)
        return context, outputs, cache

    with patch.object(functional, "linear", wraps=functional.linear) as linear:
        expected = rollout()
    assert linear.call_count == 2 + 7 * 4  # K, V and seven Q, K, V, O calls.
    draft.set_inference_optimizations(shared_rollout=True)
    with patch.object(functional, "linear", wraps=functional.linear) as linear:
        actual = rollout()
    assert linear.call_count == 1 + 7 * 2  # KV and seven QKV, O calls.
    weights = [call.args[1] for call in linear.call_args_list]
    assert weights[0].shape == (16, 16)
    assert weights[0].data_ptr() == attn.k_proj.weight.data_ptr()
    for weight in weights[1::2]:
        assert weight.shape == (32, 16)
        assert weight.data_ptr() == attn.q_proj.weight.data_ptr()
    torch.testing.assert_close(actual, expected)


@torch.no_grad()
def test_packed_attention_preserves_parameters_and_reloads(tmp_path):
    draft = _draft(True)
    attn = draft.layers[0].self_attn
    reference = copy.deepcopy(attn)
    parameters = list(attn.parameters())
    draft.set_inference_optimizations(shared_rollout=True, fused_ffn=True)
    for before, after in zip(parameters, attn.parameters(), strict=True):
        assert before is after
    draft.save_pretrained(tmp_path)
    saved = load_file(tmp_path / "model.safetensors")
    for name, value in reference.state_dict().items():
        assert torch.equal(saved[f"layers.0.self_attn.{name}"], value)

    def check():
        hidden = torch.randn(1, 2, 16, dtype=attn.q_proj.weight.dtype)
        expected = torch.cat(
            [layer(hidden) for layer in (attn.q_proj, attn.k_proj, attn.v_proj)], -1
        )
        actual = functional.linear(hidden, *attn.packed_qkv())
        torch.testing.assert_close(actual, expected)

    attn.v_proj.weight.add_(2)
    attn.k_proj.bias.add_(-1)
    check()
    for assign in (False, True):
        attn.load_state_dict(copy.deepcopy(reference.state_dict()), assign=assign)
        check()
        attn.to(torch.float64)
        check()
    draft.set_inference_optimizations()
    assert not attn.fused_qkv


def test_packed_attention_uses_regular_training_parameters():
    draft = _draft(True)
    attn = draft.layers[0].self_attn
    reference = copy.deepcopy(attn)
    draft.set_inference_optimizations(shared_rollout=True)
    hidden = torch.randn(1, 5, 16)
    rope = draft.rotary_emb(hidden, torch.arange(5)[None])
    for layer in (attn, reference):
        key, value = layer.project_context(hidden, rope)
        (key.sum() + value.sum()).backward()
    for p, q in zip(attn.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)
    draft.train()
    assert not attn.fused_qkv
    draft.eval()
    assert attn.fused_qkv
