"""Single-token embedding lookup, independent RMSNorms and concatenation."""

import logging
from functools import cache

import torch

from speculators.models.leagle.block import pool_block_embeddings

try:
    import triton
    import triton.language as tl
except (ImportError, OSError):
    triton = None
    _kernel = None

_logger = logging.getLogger(__name__)
_failed = set()
_launch_errors = (RuntimeError, ImportError)
_MAX_WIDTH = 8192

if triton is not None:
    try:
        from triton.errors import TritonError
    except ImportError:
        pass  # Older Triton distributions lack the common exception type.
    else:
        _launch_errors = (*_launch_errors, TritonError)

    @triton.jit
    def _kernel(
        ids,
        table,
        state,
        ew,
        sw,
        out,
        ee,
        se,
        vocab,
        width: tl.constexpr,
        block: tl.constexpr,
    ):
        # Two programs write adjacent halves of one input_fc row. Each has
        # its own reduction, learned weights and epsilon.
        branch = tl.program_id(0)
        cols = tl.arange(0, block)
        mask = cols < width
        if branch == 0:
            token = tl.load(ids).to(tl.int64)
            valid = (token >= 0) & (token < vocab)
            tl.device_assert(valid, "LEAGLE token out of bounds")
            row = tl.load(table + token * width + cols, mask=mask & valid, other=0.0)
            weight = tl.load(ew + cols, mask=mask, other=0.0)
            eps = ee
        else:
            row = tl.load(state + cols, mask=mask, other=0.0)
            weight = tl.load(sw + cols, mask=mask, other=0.0)
            eps = se
        x = row.to(tl.float32)
        scale = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
        # Qwen3 rounds the normalized vector before the weight multiplication.
        normalized = (x * scale).to(state.dtype.element_ty) * weight
        tl.store(out + branch * width + cols, normalized, mask=mask)


@cache
def _warn_missing_triton(device_type):
    _logger.warning(
        "LEAGLE fused input unavailable on %s, using PyTorch. "
        "Install %s to enable the fused kernel.",
        device_type,
        "triton-ascend" if device_type == "npu" else "triton",
    )


def _can_fuse(ids, state, embed_tokens, ew, sw):
    device = state.device
    if device.type not in ("cuda", "npu") or torch.is_grad_enabled():
        return False
    if triton is None:
        _warn_missing_triton(device.type)
        return False
    width = state.shape[-1]
    return (
        torch.get_device_module(device).current_device() == device.index
        and ids.shape == (1, 1)
        and ids.device == device
        and ids.dtype in (torch.int32, torch.int64)
        and state.shape == (1, 1, width)
        and state.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and isinstance(embed_tokens, torch.nn.Embedding)
        and embed_tokens.max_norm is None
        and embed_tokens.weight.shape[1:] == ew.shape == sw.shape == (width,)
        and 0 < width <= _MAX_WIDTH
        and all(
            t.device == device and t.dtype == state.dtype and t.is_contiguous()
            for t in (state, embed_tokens.weight, ew, sw)
        )
    )


def fused_input(token_ids, state, embed_tokens, fusion):
    """Return the input to input_fc in [token embedding, previous state] order."""
    e_norm, s_norm = fusion.embed_norm, fusion.state_norm
    width = state.shape[-1]
    key = (state.device, state.dtype, width)
    if key not in _failed and _can_fuse(
        token_ids, state, embed_tokens, e_norm.weight, s_norm.weight
    ):
        out = state.new_empty((1, 1, 2 * width))
        try:
            _kernel[(2,)](
                token_ids,
                embed_tokens.weight,
                state,
                e_norm.weight,
                s_norm.weight,
                out,
                e_norm.variance_epsilon,
                s_norm.variance_epsilon,
                embed_tokens.weight.shape[0],
                width,
                triton.next_power_of_2(width),
            )
        except torch.OutOfMemoryError:
            raise
        except _launch_errors as exc:
            _failed.add(key)
            _logger.warning(
                "LEAGLE fused input failed for %s, using PyTorch: %s", key, exc
            )
        else:
            return out

    embeddings = embed_tokens(token_ids)
    if embeddings.ndim > state.ndim:
        embeddings = pool_block_embeddings(embeddings)
    return torch.cat((e_norm(embeddings), s_norm(state)), dim=-1)
