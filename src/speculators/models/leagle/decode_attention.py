"""Single-query attention on the visible portion of a LEAGLE draft cache."""

import logging
from functools import cache

import torch
from torch.nn import functional

_logger = logging.getLogger(__name__)
_failed = set()
_MAX_HEADS = 256
_MAX_GQA_RATIO = 64
_MAX_KV_LENGTH = 262_144


@cache
def _warn_unavailable(reason):
    _logger.warning("LEAGLE decode attention using the configured backend: %s", reason)


def _supported(query, key, value):
    if not query.ndim == key.ndim == 4 or key.shape != value.shape:  # noqa: PLR2004
        return False
    batch, heads, queries, dim = query.shape
    return (
        batch == queries == key.shape[0] == 1
        and 0 < key.shape[1] <= heads <= _MAX_HEADS
        and heads % key.shape[1] == 0
        and heads // key.shape[1] <= _MAX_GQA_RATIO
        and 0 < key.shape[2] <= _MAX_KV_LENGTH
        and key.shape[3] == dim
        and dim in (32, 64, 128, 256)
        and query.device == key.device == value.device
        and query.dtype == key.dtype == value.dtype
        and query.dtype in (torch.float16, torch.bfloat16)
    )


def _npu_decode(op, query, key, value, scaling):
    if op is None:
        _warn_unavailable("npu_incre_flash_attention is unavailable")
        return None
    opts = {
        "num_heads": query.shape[1],
        "num_key_value_heads": key.shape[1],
        "scale_value": scaling,
    }
    # The mirrored SWA ring stores sequence-major rows. Pass the visible
    # suffix straight to the operator without repacking or repeating KV heads.
    if key.stride(1) == key.shape[-1]:
        k, v = key.transpose(1, 2), value.transpose(1, 2)
        if k.is_contiguous() and v.is_contiguous():
            return op(
                query.transpose(1, 2).contiguous(), k, v, input_layout="BSND", **opts
            )

    # An ordinary head-major static cache may have unused rows after the
    # prefix. Expose its capacity and supply the exact valid length to IFA,
    # avoiding a full prefix copy at every step. Never extend an offset slice.
    if not key.is_contiguous() and _static_prefix(key, value):
        opts["actual_seq_lengths"] = [key.shape[2]]
        shape = (1, key.shape[1], key.stride(1) // key.shape[-1], key.shape[-1])
        key = key.as_strided(shape, key.stride())
        value = value.as_strided(shape, value.stride())
    # Only other strided slices need packing here, after SWA cropping.
    result = op(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        input_layout="BNSD",
        **opts,
    )
    return result.transpose(1, 2)


def _static_prefix(key, value):
    dim = key.shape[-1]
    pitch = key.stride(1)
    return (
        key.stride() == value.stride()
        and key.stride()[-2:] == (dim, 1)
        and key.storage_offset() == value.storage_offset() == 0
        and pitch % dim == 0
        and key.shape[2] < pitch // dim <= _MAX_KV_LENGTH
        and key.untyped_storage().nbytes()
        == value.untyped_storage().nbytes()
        == key.shape[1] * pitch * key.element_size()
    )


def decode_attention(query, key, value, scaling):
    """Return [1, 1, Hq, D], or None for the caller's attention backend.

    The caller has already removed invisible KV rows. The single query attends
    to the entire remaining cache, including its own KV.
    """
    device = query.device
    if torch.is_grad_enabled() or device.type not in ("cuda", "npu"):
        return None
    if not _supported(query, key, value):
        _warn_unavailable("unsupported dtype, shape or head ratio")
        return None
    signature = (device, query.dtype, query.shape, key.shape[1])
    if signature in _failed:
        return None
    try:
        if device.type == "npu":
            op = getattr(torch.ops.npu, "npu_incre_flash_attention", None)
            return _npu_decode(op, query, key, value, scaling)
        output = functional.scaled_dot_product_attention(
            query,
            key,
            value,
            is_causal=False,
            scale=scaling,
            enable_gqa=query.shape[1] != key.shape[1],
        )
        return output.transpose(1, 2)
    except torch.OutOfMemoryError:
        raise
    except (RuntimeError, TypeError) as exc:
        _failed.add(signature)
        _logger.warning(
            "LEAGLE decode attention unavailable for %s, falling back: %s",
            signature,
            exc,
        )
        return None
