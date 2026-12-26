"""Runtime-only gate/up packing for LEAGLE proposals."""

import copy
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file
from torch.nn import functional

from .test_leagle import batch, make_model
from .test_leagle_step_decoders import grow


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(83)
    torch.set_num_threads(1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_independent_proposals_pack_once_without_extra_weight_storage(dtype):
    draft = (
        grow(
            make_model(
                layers=1,
                attention="sdpa",
                loop_mode="ffn",
                candidate_head=True,
                candidate_rerank=False,
            ),
            fusion=True,
            heads=True,
        )
        .to(dtype)
        .eval()
    )
    inputs = batch()
    args = inputs["hidden_states"].to(dtype), inputs["input_ids"][:, -1:]
    before = copy.deepcopy(draft.state_dict())
    expected = draft.propose(*args, num_tokens=3)
    draft.set_inference_optimizations(fused_ffn=True)
    for layer in draft.iter_context_layers():
        gate = layer.mlp.gate_proj.weight
        up = layer.mlp.up_proj.weight
        hidden = torch.randn(1, 1, 16, dtype=dtype)
        with patch.object(functional, "linear", wraps=functional.linear) as linear:
            layer._mlp_forward(hidden)
        assert linear.call_count == 2
        packed = linear.call_args_list[0].args[1]
        assert packed.data_ptr() == gate.data_ptr()
        assert packed.data_ptr() + gate.nbytes == up.data_ptr()
        assert packed.nbytes == gate.nbytes + up.nbytes
    torch.testing.assert_close(draft.propose(*args, num_tokens=3), expected)
    torch.testing.assert_close(draft.state_dict(), before, atol=0, rtol=0)
    draft.set_inference_optimizations(fused_ffn=False)
    assert not any(layer.fused_ffn for layer in draft.iter_context_layers())
    torch.testing.assert_close(draft.propose(*args, num_tokens=3), expected)


@torch.no_grad()
def test_packed_parameters_round_trip_and_update_without_stale_weights(tmp_path):
    draft = make_model(layers=1).eval()
    layer = draft.layers[0]
    draft.set_inference_optimizations(fused_ffn=True)
    draft.save_pretrained(tmp_path)
    saved = load_file(tmp_path / "model.safetensors")
    restored = make_model(layers=1).eval().layers[0]
    restored.load_state_dict(
        {
            key.removeprefix("layers.0."): value
            for key, value in saved.items()
            if key.startswith("layers.0.")
        }
    )
    hidden = torch.randn(1, 1, 16)
    torch.testing.assert_close(
        layer._mlp_forward(hidden), restored._mlp_forward(hidden)
    )
    layer.mlp.up_proj.weight.add_(0.2)
    layer.mlp.gate_proj.weight.normal_()
    torch.testing.assert_close(
        layer._mlp_forward(hidden), layer.mlp(layer.post_attention_layernorm(hidden))
    )
    for assign in (False, True):
        state = make_model(layers=1).layers[0].state_dict()
        layer.load_state_dict(state, assign=assign)
        for dtype in (torch.float32, torch.float64):
            layer.to(dtype)
            x = hidden.to(dtype)
            expected = layer.mlp(layer.post_attention_layernorm(x))
            torch.testing.assert_close(layer._mlp_forward(x), expected)


def test_training_and_grad_enabled_eval_use_original_parameters_and_gradients():
    draft = make_model(layers=1).eval()
    layer = draft.layers[0]
    reference = copy.deepcopy(layer)
    parameters = list(layer.parameters())
    optimizer = torch.optim.SGD(parameters, lr=0.1)
    draft.set_inference_optimizations(fused_ffn=True)
    hidden = torch.randn(1, 2, 16)
    with patch.object(layer.mlp, "forward", wraps=layer.mlp.forward) as mlp:
        layer._mlp_forward(hidden)
        draft.train()
        with torch.no_grad():
            layer._mlp_forward(hidden)
        layer._mlp_forward(hidden).sum().backward()
        assert mlp.call_count == 3
    reference._mlp_forward(hidden).sum().backward()
    for saved, actual, expected in zip(
        parameters, layer.parameters(), reference.parameters(), strict=True
    ):
        assert actual is saved
        torch.testing.assert_close(actual.grad, expected.grad)
    optimizer.step()
    draft.eval()
    with torch.no_grad():
        torch.testing.assert_close(
            layer._mlp_forward(hidden),
            layer.mlp(layer.post_attention_layernorm(hidden)),
        )


def test_frozen_positions_stay_unfused_during_step_training():
    draft = grow(make_model(layers=1)).eval()
    draft.set_inference_optimizations(fused_ffn=True)
    draft.train()
    assert not draft.layers[0].training
    assert not any(layer.fused_ffn for layer in draft.iter_context_layers())
    draft.eval()
    assert all(layer.fused_ffn for layer in draft.iter_context_layers())


@torch.inference_mode()
def test_ascend_swiglu_matches_unfused_bfloat16():
    npu = getattr(torch, "npu", None)
    swiglu = getattr(torch.ops.npu, "npu_swiglu", None)
    if npu is None or not npu.is_available() or swiglu is None:
        pytest.skip("requires Ascend with npu_swiglu")
    layer = make_model(layers=1).eval().layers[0].to("npu", dtype=torch.bfloat16)
    hidden = torch.randn(1, 1, 16, device="npu", dtype=torch.bfloat16)
    expected = layer._mlp_forward(hidden)
    layer.set_fused_ffn(True)
    with patch.object(torch.ops.npu, "npu_swiglu", wraps=swiglu) as fused:
        actual = layer._mlp_forward(hidden)
    fused.assert_called_once()
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=2e-2)
