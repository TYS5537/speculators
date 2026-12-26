"""One-query GQA with windowed, ring and static LEAGLE caches."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional

from speculators.models.leagle import decode_attention as decode


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(52)
    torch.set_num_threads(1)


def _inputs(layout, device="cpu", dtype=torch.bfloat16):
    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=dtype)

    def kv():
        if layout == "ring":
            return rand(1, 43, 2, 128)[:, 7:24].transpose(1, 2)
        if layout == "prefix":
            storage = rand(1, 2, 37, 128)
            storage[:, :, 17:] = 100
            return storage[:, :, :17]
        if layout == "slice":
            return rand(1, 2, 42, 128)[:, :, 5:22]
        return rand(1, 2, 17, 128)

    return rand(1, 8, 1, 128), kv(), kv(), 0.11


def _reference(q, k, v, scale):
    repeat = q.shape[1] // k.shape[1]
    return (
        functional.scaled_dot_product_attention(
            q.float(),
            k.float().repeat_interleave(repeat, dim=1),
            v.float().repeat_interleave(repeat, dim=1),
            scale=scale,
        )
        .transpose(1, 2)
        .to(q.dtype)
    )


@pytest.mark.parametrize("layout", ["dense", "prefix", "slice", "ring"])
@torch.inference_mode()
def test_ascend_uses_visible_rows_and_preserves_gqa(layout):
    query, key, value, scaling = _inputs(layout)
    assert decode._supported(query, key, value)
    expected = _reference(query, key, value, scaling)

    def kernel(
        q,
        k,
        v,
        *,
        input_layout,
        num_heads,
        num_key_value_heads,
        scale_value,
        actual_seq_lengths=None,
    ):
        assert (num_heads, num_key_value_heads, scale_value) == (8, 2, 0.11)
        assert input_layout == ("BSND" if layout == "ring" else "BNSD")
        assert all(x.is_contiguous() for x in (q, k, v))
        if layout != "slice":
            assert k.data_ptr() == key.data_ptr()
            assert v.data_ptr() == value.data_ptr()
        if layout == "ring":
            q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        if layout == "prefix":
            assert k.shape[2] == 37
            assert actual_seq_lengths == [17]
            k, v = k[:, :, :17], v[:, :, :17]
        else:
            assert actual_seq_lengths is None
        assert k.shape == v.shape == (1, 2, 17, 128)
        result = _reference(q, k, v, scale_value)
        return result if input_layout == "BSND" else result.transpose(1, 2)

    actual = decode._npu_decode(kernel, query, key, value, scaling)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_unsupported_and_cpu_fallback():
    q, k, v, scale = _inputs("ring")
    assert not decode._supported(q.float(), k, v)
    assert not decode._supported(q[:, :3], k, v)
    assert not decode._supported(q.expand(-1, -1, 2, -1), k, v)
    assert not decode._supported(q, k, v[:, :, :5])
    assert decode.decode_attention(q, k, v, scale) is None
    with torch.no_grad():
        assert decode.decode_attention(q, k, v, scale) is None


@torch.inference_mode()
def test_unsupported_operator_is_skipped_after_failure(monkeypatch):
    monkeypatch.setattr(decode, "_failed", set())
    monkeypatch.setattr(decode, "_supported", lambda *_: True)
    q, k, v, scale = _inputs("dense")
    query = SimpleNamespace(device=torch.device("cuda"), dtype=q.dtype, shape=q.shape)
    with patch.object(functional, "scaled_dot_product_attention") as op:
        op.side_effect = torch.OutOfMemoryError
        with pytest.raises(torch.OutOfMemoryError):
            decode.decode_attention(query, k, v, scale)
        op.side_effect = NotImplementedError
        for _ in range(2):
            assert decode.decode_attention(query, k, v, scale) is None
        assert op.call_count == 2


@pytest.mark.parametrize("layout", ["dense", "prefix", "slice", "ring"])
@torch.inference_mode()
def test_accelerator_matches_reference(layout):
    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cuda"
    if not getattr(torch, device).is_available():
        pytest.skip("requires Ascend or CUDA")
    if device == "npu" and not hasattr(torch.ops.npu, "npu_incre_flash_attention"):
        pytest.skip("requires npu_incre_flash_attention")
    q, k, v, scale = _inputs(layout, device, dtype=torch.float16)
    expected = _reference(q.cpu(), k.cpu(), v.cpu(), scale)
    actual = decode.decode_attention(q, k, v, scale)
    assert actual is not None
    torch.testing.assert_close(actual.cpu(), expected, atol=0.005, rtol=0.005)
