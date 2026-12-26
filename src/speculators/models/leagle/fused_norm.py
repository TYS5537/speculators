"""Inference-only residual addition and normalization for LEAGLE."""

import logging
from functools import cache

import torch


@cache
def _warn_missing_kernel():
    logging.getLogger(__name__).warning(
        "LEAGLE npu_add_rms_norm unavailable, using separate residual and RMSNorm"
    )


def _add_rms_op(device):
    if device.type == "npu":
        return getattr(torch.ops.npu, "npu_add_rms_norm", None)
    return None


def add_rms_norm(residual, update, norm):
    """Return the raw residual stream and the normalized sublayer input."""
    op = _add_rms_op(residual.device)
    if op is None and residual.device.type == "npu":
        _warn_missing_kernel()
    if (
        op is not None
        and not torch.is_grad_enabled()
        and residual.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and residual.dtype == update.dtype == norm.weight.dtype
        and residual.device == update.device == norm.weight.device
        and residual.numel()
        and residual.shape == update.shape
        and residual.shape[-1:] == norm.weight.shape
    ):
        try:
            # Ascend also returns reciprocal RMS, which only backward needs.
            normalized, _, summed = op(
                residual, update, norm.weight, norm.variance_epsilon
            )
        except NotImplementedError:
            # Some installations expose the schema without the kernel.
            _warn_missing_kernel()
        else:
            return summed, normalized
    summed = residual + update
    return summed, norm(summed)
