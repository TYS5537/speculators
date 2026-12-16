"""Optional Ascend A3 loss for a frozen Qwen3-4B head and cached CE + TV."""

import ctypes
import logging
import os
from functools import lru_cache
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

_HIDDEN = 2560
_VOCAB = 151936
_MAX_ROWS = 512
_SPEC = (6400, 7680, 11264, 2, 1, 1)
# Two bitmaps, each rounded to a 32-byte transfer boundary.
_MASK_BYTES = 2 * ((_VOCAB + 255) // 256) * 32
_LIBRARY = Path(__file__).with_name("ascend") / "leagle_vector.so"


@lru_cache
def _load(device):
    npu = torch.get_device_module("npu")
    if npu.get_device_name(device) != "Ascend910_9372":
        return None
    if not _LIBRARY.is_file():
        raise RuntimeError(
            "Build the LEAGLE Ascend loss with "
            "bash src/speculators/models/leagle/ascend/build.sh first"
        )
    lib = ctypes.CDLL(str(_LIBRARY))
    # The backward ABI reuses the teacher pointer for the saved masks.
    if lib.leagle_gate_bytes() != _MASK_BYTES or any(
        lib.leagle_spec(i) != value for i, value in enumerate(_SPEC)
    ):
        raise RuntimeError("Incompatible LEAGLE Ascend loss build")
    lib.launch_native.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 5
    lib.launch_native.restype = None
    logging.getLogger(__name__).info("Using the LEAGLE Ascend C loss on NPU %d", device)
    return lib, npu.get_device_properties(device).vector_core_num


def _project(hidden, weight, metrics=False):
    logits = torch.mm(hidden[0], weight.t())
    predicted = logits.argmax(-1) if metrics else None
    # Match the eager NPU path. The two terms round at different points.
    with torch.autocast("npu", enabled=False):
        logs = logits.log_softmax(-1)
        probs = logits[None].softmax(-1, dtype=torch.float32)
    return logs, probs, predicted


class _VectorLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, teacher, slots, ids, metrics, kernel):
        lib, cores = kernel
        n = slots.numel()
        logs, probs, predicted = _project(hidden, weight, metrics)
        state = teacher.new_empty(n, 8)
        masks = teacher.new_empty(n, _MASK_BYTES, dtype=torch.uint8)
        stream = torch.get_device_module("npu").current_stream().npu_stream
        lib.launch_native(
            stream,
            logs.data_ptr(),
            teacher.data_ptr(),
            slots.data_ptr(),
            ids.data_ptr(),
            state.data_ptr(),
            masks.data_ptr(),
            None,
            probs.data_ptr(),
            n,
            teacher.shape[1],
            min(n, cores),
            int(metrics),
            0,
        )
        if predicted is not None:
            state[:, 5].copy_(predicted)
        ctx.kernel = kernel
        ctx.save_for_backward(hidden, weight, masks, slots, ids, state)
        metadata = state[:, 5:7]
        ctx.mark_non_differentiable(metadata)
        return state[None, :, 0], state[None, :, 1], metadata

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_ce, grad_tv, _grad_metadata):
        hidden, weight, masks, slots, ids, state = ctx.saved_tensors
        lib, cores = ctx.kernel
        n = slots.numel()
        # Only this private replay buffer is overwritten with the logits gradient.
        dz, probs, _ = _project(hidden, weight)
        grad_ce, grad_tv = grad_ce.contiguous(), grad_tv.contiguous()
        stream = torch.get_device_module("npu").current_stream().npu_stream
        lib.launch_native(
            stream,
            dz.data_ptr(),
            masks.data_ptr(),
            slots.data_ptr(),
            ids.data_ptr(),
            state.data_ptr(),
            grad_ce.data_ptr(),
            grad_tv.data_ptr(),
            probs.data_ptr(),
            n,
            masks.shape[1],
            min(n, cores),
            0,
            1,
        )
        dh = torch.mm(dz, weight).unsqueeze(0)
        return dh, None, None, None, None, None, None


def _supported_inputs(hidden, weight, teacher, slots, ids):
    n = slots.numel()
    return (
        0 < n <= _MAX_ROWS
        and hidden.shape == (1, n, _HIDDEN)
        and hidden.dtype in (torch.float32, torch.bfloat16)
        and weight.shape == (_VOCAB, _HIDDEN)
        and weight.dtype == torch.bfloat16
        and not weight.requires_grad
        and teacher.shape == (1, ids.numel(), _VOCAB)
        and teacher.dtype == torch.float32
        and not teacher.requires_grad
        and ids.numel() > 0
        and ids.shape == (1, ids.numel())
        and ids.dtype == torch.long
        and slots.shape == (n,)
        and slots.dtype == torch.long
        and all(
            x.device == hidden.device and x.is_contiguous()
            for x in (hidden, weight, teacher, slots, ids)
        )
    )


def try_vector_loss(objective, hidden, plan, gradients):
    """Return the masked chunk result, or None to run the existing code."""
    cache = objective.teacher_cache
    if (
        hidden.device.type != "npu"
        or os.environ.get("LEAGLE_ASCEND_VECTOR_LOSS") != "1"
        or not torch.is_grad_enabled()
        or not objective.checkpoint_chunks
        or gradients is not None
        or objective.model.config.leagle_block_size != 1
        or objective.shared_normalization
        or objective.candidate_loss is not None
        or objective.down_weight is not None
        or set(objective.loss_config) != {"ce", "tv"}
        or cache is None
        or plan is None
        or plan.hits is not None
        or plan.misses is not None
        or plan.width != plan.slots.numel()
        or not torch.is_autocast_enabled("npu")
        or torch.get_autocast_dtype("npu") != torch.bfloat16
        or not _supported_inputs(
            hidden, objective.draft_weight, cache.probs, plan.slots, cache.ids
        )
    ):
        return None
    device = torch.get_device_module("npu").current_device()
    if device != hidden.device.index:
        return None
    kernel = _load(device)
    if kernel is None:
        return None
    metrics = objective.collect_metrics
    ce, tv, meta = _VectorLoss.apply(
        hidden.bfloat16(),
        objective.draft_weight,
        cache.probs,
        plan.slots,
        cache.ids,
        metrics,
        kernel,
    )
    values = {"ce": ce, "tv": tv}
    terms = tuple(values[key] for key in objective.loss_config)
    pred = meta[None, :, 0].long() if metrics else None
    target = meta[None, :, 1].long() if metrics else None
    overlap = (1.0 - tv.detach()).clamp(0, 1) if metrics else None
    return terms, pred, target, overlap, None
