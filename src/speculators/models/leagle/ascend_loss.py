"""Optional Ascend A2/A3 loss for a frozen projection and cached CE + TV."""

import ctypes
import logging
import os
import re
from functools import lru_cache
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

# Labels and predicted IDs travel through the FP32 metadata buffer.
_MAX_VOCAB = 1 << 24
_MATRIX_NDIM = 2
# Both row counts are C int arguments. Row offsets in the kernel are int64.
_MAX_ROWS = (1 << 31) - 1
_SPEC = (6400, 7680, 11264, 2, 1, 1)
# The packed build in ascend/stream.asc targets a 192 KiB per-core UB.
_UB_BYTES = 192 * 1024
_LIBRARY = Path(__file__).with_name("ascend") / "leagle_vector.so"


def _mask_bytes(vocab):
    # The equality and less-than-or-equal masks have separate 32-byte pitches.
    return 2 * ((vocab + 255) // 256) * 32


def _targets_dav_2201(npu, device, props):
    # CUDA-style major/minor values in torch_npu can be user-configured.
    for key in ("npu_arch", "arch", "architecture"):
        arch = getattr(props, key, None)
        if arch is not None and str(arch).strip():
            target = str(arch).strip().lower().replace("_", "-")
            return target in {"2201", "dav-2201"}

    # torch_npu 2.10 normally exposes the SoC name only. The older
    # Ascend910B (without a numeric suffix) does not belong to A2.
    name = (getattr(props, "name", None) or "").strip() or npu.get_device_name(device)
    return (
        re.fullmatch(
            r"Ascend\s*910(?:B[1-9][0-9]*[A-Z]?(?:-\d+)?|_93\d{2})", name.strip(), re.I
        )
        is not None
    )


def _vector_cores(npu, device):
    """Return the active device's launch limit, or None for the reference path."""
    try:
        props = npu.get_device_properties(device)
        cores = getattr(props, "vector_core_num", None)
        if (
            type(cores) is not int
            or cores <= 0
            or not _targets_dav_2201(npu, device, props)
        ):
            return None
        # BF16 is queried for the current NPU. The caller checks its index.
        supports_bf16 = getattr(npu, "is_bf16_supported", None)
        if supports_bf16 is not None and not supports_bf16():
            return None
        # torch_npu reports UB bytes per vector core as ubuf_size when available.
        for key in ("ubuf_size", "ub_size_per_core", "ub_size_bytes", "ub_size"):
            size = getattr(props, key, None)
            if size is not None and (type(size) is not int or size < _UB_BYTES):
                return None
    except (AttributeError, RuntimeError, TypeError, ValueError):
        # A driver that cannot answer a capability query cannot qualify the kernel.
        return None
    return cores


@lru_cache
def _load(device):
    cores = _vector_cores(torch.get_device_module("npu"), device)
    if cores is None:
        return None
    if not _LIBRARY.is_file():
        raise RuntimeError(
            "Build the LEAGLE Ascend loss with "
            "bash src/speculators/models/leagle/ascend/build.sh first"
        )
    lib = ctypes.CDLL(str(_LIBRARY))
    # An old library accepts the same argument count but interprets the
    # vocabulary as a metrics flag. Never launch it on a different row stride.
    if (
        not hasattr(lib, "launch_native_v2")
        or not hasattr(lib, "leagle_gate_bytes_v2")
        or any(lib.leagle_spec(i) != value for i, value in enumerate(_SPEC))
        or any(lib.leagle_gate_bytes_v2(v) != _mask_bytes(v) for v in (256, 257))
    ):
        raise RuntimeError("Rebuild the LEAGLE Ascend loss with ascend/build.sh")
    lib.launch_native_v2.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 5
    lib.launch_native_v2.restype = None
    logging.getLogger(__name__).info(
        "Using the LEAGLE Ascend C loss on NPU %d with %d vector cores", device, cores
    )
    return lib, cores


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
        vocab = weight.shape[0]
        masks = teacher.new_empty(n, _mask_bytes(vocab), dtype=torch.uint8)
        stream = torch.get_device_module("npu").current_stream().npu_stream
        lib.launch_native_v2(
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
            vocab,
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
        lib.launch_native_v2(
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
            weight.shape[0],
            1,
        )
        dh = torch.mm(dz, weight).unsqueeze(0)
        return dh, None, None, None, None, None, None


def _supported_inputs(hidden, weight, teacher, slots, ids):
    if weight.ndim != _MATRIX_NDIM:
        return False
    vocab, width = weight.shape
    n = slots.numel()
    return (
        0 < n <= _MAX_ROWS
        and 0 < vocab <= _MAX_VOCAB
        and width > 0
        and hidden.shape == (1, n, width)
        and hidden.dtype in (torch.float32, torch.bfloat16)
        and weight.dtype == torch.bfloat16
        and not weight.requires_grad
        and teacher.shape == (1, ids.numel(), vocab)
        and teacher.dtype == torch.float32
        and not teacher.requires_grad
        and 0 < ids.numel() <= _MAX_ROWS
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
