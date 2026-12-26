"""Single-token Q/K RMSNorm and NeoX RoPE for packed LEAGLE inference."""

import logging
from functools import cache

import torch

from speculators.models.dflash.model_definitions import _rotate_half

try:
    import triton
    import triton.language as tl
except (ImportError, OSError):
    triton = None
    _kernel = None

_logger = logging.getLogger(__name__)
_failed = set()
_launch_errors = (RuntimeError, ImportError)

if triton is not None:
    try:
        from triton.errors import TritonError
    except ImportError:
        pass  # Older Triton distributions lack the common exception type.
    else:
        _launch_errors = (*_launch_errors, TritonError)

    @triton.jit
    def _kernel(x, qw, kw, cos, sin, out, qe, ke, nq: tl.constexpr, half: tl.constexpr):
        # One program owns both halves of a single Q or K head.
        head = tl.program_id(0)
        lo = tl.arange(0, half)
        hi = lo + half
        base = head * (2 * half)
        a = tl.load(x + base + lo).to(tl.float32)
        b = tl.load(x + base + hi).to(tl.float32)
        if head < nq:
            left, right = tl.load(qw + lo), tl.load(qw + hi)
            eps = qe
        else:
            left, right = tl.load(kw + lo), tl.load(kw + hi)
            eps = ke
        variance = tl.sum(a * a + b * b, axis=0) / (2 * half)
        scale = tl.rsqrt(variance + eps)
        # Qwen3 rounds the normalized activation before the learned scale.
        dtype = x.dtype.element_ty
        a = ((a * scale).to(dtype) * left).to(dtype)
        b = ((b * scale).to(dtype) * right).to(dtype)
        ac = (a * tl.load(cos + lo)).to(dtype)
        bs = (b * tl.load(sin + lo)).to(dtype)
        bc = (b * tl.load(cos + hi)).to(dtype)
        a_sin = (a * tl.load(sin + hi)).to(dtype)
        tl.store(out + base + lo, ac - bs)
        tl.store(out + base + hi, bc + a_sin)


def _batched(qk, nq, qw, kw, cos, sin, qe, ke):
    """Reduce and rotate all heads together on devices without a fused kernel."""
    x = qk.float()
    variance = x.square().mean(-1, keepdim=True)
    if qe == ke:
        variance = variance + qe
    else:
        variance = torch.cat((variance[:nq] + qe, variance[nq:] + ke))
    x = (x * torch.rsqrt(variance)).to(qk.dtype)
    x = torch.cat((qw * x[:nq], kw * x[nq:]))
    return x * cos.reshape(-1) + _rotate_half(x) * sin.reshape(-1)


@cache
def _warn_missing_triton(device_type):
    _logger.warning(
        "LEAGLE QK RoPE on %s is using the PyTorch fallback because Triton "
        "is unavailable. Install %s to enable the fused kernel.",
        device_type,
        "triton-ascend" if device_type == "npu" else "triton",
    )


def _can_fuse(qk, qw, kw, cos, sin):
    if qk.device.type not in ("cuda", "npu"):
        return False
    if triton is None:
        _warn_missing_triton(qk.device.type)
        return False
    dim = qk.shape[1]
    return (
        not torch.is_grad_enabled()
        and torch.get_device_module(qk.device).current_device() == qk.device.index
        and qk.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and dim in (32, 64, 128, 256)
        and qk.is_contiguous()
        and all(
            t.device == qk.device
            and t.dtype == qk.dtype
            and t.numel() == dim
            and t.is_contiguous()
            for t in (qw, kw, cos, sin)
        )
    )


def fused_qk_rope(qk, nq, q_norm, k_norm, cos, sin):
    """Read [Q heads | K heads, head_dim] without touching the packed V tail."""
    qw, kw = q_norm.weight, k_norm.weight
    qe, ke = q_norm.variance_epsilon, k_norm.variance_epsilon
    heads, dim = qk.shape
    key = (qk.device, qk.dtype, nq, dim)
    result = None
    if key not in _failed and _can_fuse(qk, qw, kw, cos, sin):
        out = torch.empty_like(qk)
        try:
            _kernel[(heads,)](qk, qw, kw, cos, sin, out, qe, ke, nq, dim // 2)
        except torch.OutOfMemoryError:
            raise
        except _launch_errors as exc:
            _failed.add(key)
            _logger.warning(
                "Fused QK RoPE unavailable for %s, using PyTorch: %s", key, exc
            )
        else:
            result = out
    if result is None:
        result = _batched(qk, nq, qw, kw, cos, sin, qe, ke)
    heads_view = result.view(1, heads, 1, dim)
    return heads_view[:, :nq], heads_view[:, nq:]
