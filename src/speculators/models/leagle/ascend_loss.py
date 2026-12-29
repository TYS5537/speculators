"""Optional Ascend A2/A3 loss for dense or factorized heads and cached CE + TV."""

import hashlib
import logging
import os
import platform
import re
from ctypes import CDLL, c_int, c_void_p
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from shutil import which
from subprocess import CalledProcessError, run
from tempfile import TemporaryDirectory

import torch
from filelock import FileLock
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
_LOGGER = logging.getLogger(__name__)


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


def _build_tag(toolkit):
    # build.sh exports this symbol so copying a stale .so cannot refresh its age.
    digest = hashlib.sha256()
    for name in ("build.sh", "stream.asc", "layout.h"):
        digest.update(_LIBRARY.with_name(name).read_bytes())
    if toolkit:
        for name in ("version.cfg", "version.info"):
            version = toolkit / name
            if version.is_file():
                digest.update(version.read_bytes())
    return f"leagle_build_{digest.hexdigest()}"


def _open_library(path, tag):
    if not path.is_file():
        return None
    try:
        lib = CDLL(str(path))
    except OSError as exc:
        _LOGGER.warning("Cannot load %s (%s)", path, exc)
        return None

    # An old library interprets the vocabulary argument as a metrics flag.
    required = (tag, "launch_native_v2", "leagle_gate_bytes_v2", "leagle_spec")
    if (
        not all(hasattr(lib, name) for name in required)
        or any(lib.leagle_spec(i) != value for i, value in enumerate(_SPEC))
        or any(lib.leagle_gate_bytes_v2(v) != _mask_bytes(v) for v in (256, 257))
    ):
        _LOGGER.warning("Ignoring incompatible LEAGLE Ascend library %s", path)
        return None
    lib.launch_native_v2.argtypes = [c_void_p] * 9 + [c_int] * 5
    lib.launch_native_v2.restype = None
    return lib


def _build_library(target, tag):
    bash = which("bash")
    if not (bash and os.getenv("ASCEND_HOME_PATH") and which("bisheng")):
        raise RuntimeError(
            "Building the LEAGLE Ascend loss requires ASCEND_HOME_PATH, bash and "
            "bisheng on PATH. Source CANN or set LEAGLE_ASCEND_VECTOR_LOSS=0."
        )
    script = _LIBRARY.with_name("build.sh")
    _LOGGER.info("Building the LEAGLE Ascend C loss at %s", target)
    with TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / target.name
        try:
            run([bash, str(script), str(staged)], check=True)  # noqa: S603
        except (OSError, CalledProcessError) as exc:
            raise RuntimeError(f"Failed to build LEAGLE with {script}") from exc
        lib = _open_library(staged, tag)
        if lib is None:
            raise RuntimeError(f"Incompatible LEAGLE Ascend loss built by {script}")
        # Publish only a validated binary and keep its fresh dlopen handle.
        staged.replace(target)
        return lib


def _load_or_build():
    home = os.getenv("ASCEND_HOME_PATH")
    toolkit = Path(home).resolve() if home else None
    tag = _build_tag(toolkit)
    key = hashlib.sha256(f"{platform.machine()}:{toolkit}:{tag}".encode()).hexdigest()
    root = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    target = root.resolve() / "speculators" / "leagle" / key / _LIBRARY.name
    for path in (target, _LIBRARY):
        if lib := _open_library(path, tag):
            return lib
    target.parent.mkdir(parents=True, exist_ok=True)
    # Some ranks never see an eligible chunk. A collective here would deadlock.
    with FileLock(str(target) + ".lock"):
        return _open_library(target, tag) or _build_library(target, tag)


@lru_cache
def _load(device):
    cores = _vector_cores(torch.get_device_module("npu"), device)
    if cores is None:
        return None
    lib = _load_or_build()
    _LOGGER.info(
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
        # In the factorized path hidden is the saved BF16 reduced activation.
        # Both consumers use the same dz. Keep the transpose as a view so that
        # computing the weight gradient does not copy the full logits matrix.
        del probs
        dh = torch.mm(dz, weight).unsqueeze(0) if ctx.needs_input_grad[0] else None
        dw = torch.mm(dz.t(), hidden[0]) if ctx.needs_input_grad[1] else None
        return dh, dw, None, None, None, None, None


def _supported_inputs(hidden, weight, teacher, slots, ids, down_weight=None):
    if weight.ndim != _MATRIX_NDIM:
        return False
    vocab, width = weight.shape
    types = (torch.float32, torch.bfloat16)
    if down_weight is None:
        if weight.dtype != torch.bfloat16 or weight.requires_grad:
            return False
    else:
        if (
            down_weight.ndim != _MATRIX_NDIM
            or down_weight.shape[0] != width
            or not 0 < width <= vocab
            or width > down_weight.shape[1]
            or weight.dtype not in types
            or down_weight.dtype not in types
            or down_weight.device != hidden.device
            or not down_weight.is_contiguous()
        ):
            return False
        width = down_weight.shape[1]
    n = slots.numel()
    return (
        0 < n <= _MAX_ROWS
        and 0 < vocab <= _MAX_VOCAB
        and width > 0
        and hidden.shape == (1, n, width)
        and hidden.dtype in types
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


def _dense_cache_layout(ops, *tensors):
    """Pointers passed to Ascend C must refer to linear rows, even on NPU."""
    try:
        return all(str(ops.get_npu_format(t)) in ("ND", "NCHW") for t in tensors)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False


def _projection_inputs(objective, hidden):
    """Keep the first linear in autograd and checkpoint just the large head."""
    weight = objective.draft_weight
    if objective.down_weight is None:
        return hidden.bfloat16(), weight

    reduced = torch.nn.functional.linear(hidden, objective.down_weight)
    if weight.dtype == torch.float32:
        # Keep the cast differentiable. TrainingObjective lives for one forward
        # only, so separate chunks can share a cast without crossing an update.
        if (
            weight.is_leaf
            and weight.requires_grad
            and torch.is_autocast_cache_enabled()
        ):
            if objective.vector_up_weight is None:
                objective.vector_up_weight = weight.bfloat16()
            weight = objective.vector_up_weight
        else:
            weight = weight.bfloat16()
    return reduced, weight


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
        or set(objective.loss_config) != {"ce", "tv"}
        or cache is None
        or plan is None
        or plan.hits is not None
        or plan.misses is not None
        or plan.width != plan.slots.numel()
        or not torch.is_autocast_enabled("npu")
        or torch.get_autocast_dtype("npu") != torch.bfloat16
        or not _supported_inputs(
            hidden,
            objective.draft_weight,
            cache.probs,
            plan.slots,
            cache.ids,
            objective.down_weight,
        )
    ):
        return None
    device = torch.get_device_module("npu").current_device()
    if device != hidden.device.index:
        return None
    # A contiguous PyTorch view can still wrap a blocked device format.
    try:
        ops = import_module("torch_npu")
    except ImportError:
        return None
    if not _dense_cache_layout(ops, cache.probs, cache.ids, plan.slots):
        return None
    kernel = _load(device)
    if kernel is None:
        return None
    metrics = objective.collect_metrics
    projected, weight = _projection_inputs(objective, hidden)
    ce, tv, meta = _VectorLoss.apply(
        projected,
        weight,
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
