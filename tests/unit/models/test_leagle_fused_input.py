"""Independent scales and FP32 reductions in single-token draft input fusion."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from speculators.models.leagle import fused_input as fusion

from .test_leagle import batch, make_model


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(47)
    torch.set_num_threads(1)


def _inputs(dtype, device="cpu"):
    size = 2560
    tokens = torch.tensor([[1, 6, 2]], device=device)[:, 1:2]
    state = torch.randn(1, 1, size, device=device, dtype=dtype)
    embed = torch.nn.Embedding(7, size, device=device, dtype=dtype)
    norms = SimpleNamespace(
        embed_norm=Qwen3RMSNorm(size, eps=0.1).to(device, dtype),
        state_norm=Qwen3RMSNorm(size, eps=1e-6).to(device, dtype),
    )
    with torch.no_grad():
        norms.embed_norm.weight.uniform_(0.1, 0.5)
        norms.state_norm.weight.uniform_(-1.0, -0.25)
    return tokens, state, embed, norms


def _reference(ids, state, embed, norms):
    return torch.cat((norms.embed_norm(embed(ids)), norms.state_norm(state)), dim=-1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_fallback_weights_and_gradients(dtype):
    args = _inputs(dtype)
    args[1].requires_grad_(True)
    with patch.object(fusion, "_kernel") as kernel:
        actual = fusion.fused_input(*args)
        expected = _reference(*args)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        params = (
            args[1],
            args[2].weight,
            args[3].embed_norm.weight,
            args[3].state_norm.weight,
        )
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), params),
            torch.autograd.grad(expected.sum(), params),
        )
        kernel.assert_not_called()


@torch.inference_mode()
def test_launch_arguments_and_compile_failure(monkeypatch):
    args = _inputs(torch.bfloat16)
    expected = _reference(*args)
    monkeypatch.setattr(fusion, "_can_fuse", lambda *_: True)
    monkeypatch.setattr(fusion, "_failed", set())
    monkeypatch.setattr(
        fusion, "triton", SimpleNamespace(next_power_of_2=lambda _: 4096)
    )

    def run(ids, table, state, ew, sw, out, ee, se, vocab, width, block):
        assert (ee, se, vocab, width, block) == (0.1, 1e-6, 7, 2560, 4096)
        assert ew is args[3].embed_norm.weight
        assert sw is args[3].state_norm.weight
        assert ids is args[0]
        assert state is args[1]
        assert table is args[2].weight
        out.copy_(expected)

    with patch.object(fusion, "_kernel") as kernel:
        launch = kernel.__getitem__.return_value
        launch.side_effect = run
        torch.testing.assert_close(fusion.fused_input(*args), expected)
        kernel.__getitem__.assert_called_once_with((2,))
        launch.side_effect = RuntimeError("compilation unavailable")
        for _ in range(2):
            torch.testing.assert_close(fusion.fused_input(*args), expected)
        assert launch.call_count == 2


@torch.inference_mode()
def test_seven_calls_and_opt_out():
    draft = make_model(layers=1, loops=1, attention="sdpa").eval()
    inputs = batch()
    args = inputs["hidden_states"], inputs["input_ids"][:, -1:]
    expected = draft.propose(*args, num_tokens=7)
    with patch.object(fusion, "fused_input", wraps=fusion.fused_input) as fused:
        draft.set_inference_optimizations(fused_input=True)
        actual = draft.propose(*args, num_tokens=7)
        assert fused.call_count == 7
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        draft.set_inference_optimizations()
        draft.propose(*args, num_tokens=1)
        assert fused.call_count == 7


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_triton_fused_input(dtype):
    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cuda"
    if fusion.triton is None or not getattr(torch, device).is_available():
        pytest.skip("requires CUDA or Ascend with Triton")
    args = _inputs(dtype, device)
    expected = _reference(*args)
    with patch.object(
        args[2], "forward", side_effect=AssertionError("unexpected fallback")
    ):
        actual = fusion.fused_input(*args)
    tol = 0.02 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
