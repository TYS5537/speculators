"""SpecZip PCA-RWF for a shared cache of auxiliary hidden states.

Escaped auxiliary rows remain in BF16. The teacher is independent of PCA and
can store BF16 or FP8 hidden states, or an adaptive top-k distribution.
See Appendix A of https://arxiv.org/abs/2611.35534 for the auxiliary bit budget.
"""

from __future__ import annotations

import hashlib
import math
from bisect import bisect_right
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from safetensors.torch import load_file, save_file

from hs_connectors.fp8_utils import dequantize_fp8_tensor, quantize_tensor_to_fp8
from hs_connectors.speczip_bits import CodeLayout, allocate_bits

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from contextlib import AbstractContextManager
    from pathlib import Path

    BatchSource = Callable[[], Iterable[torch.Tensor]]
    FitProgress = Callable[
        [str, bool], AbstractContextManager[Callable[[int], None] | None]
    ]
    TeacherProjector = Callable[[torch.Tensor, float], dict[str, torch.Tensor]]

# Keep the original BF16 and FP8 codebooks and SHA-256 fingerprints unchanged.
_TEACHER_VERSIONS = {"bf16": 1, "fp8": 2, "topk": 3}
_TEACHER_SCALES = "speczip_teacher_scales"
_TOPK_FIELDS = (
    "speczip_teacher_offsets",
    "speczip_teacher_ids",
    "speczip_teacher_probs",
    "speczip_teacher_tail",
)
_MASS_TOLERANCE = 1e-5
_VALIDATION_ENTRIES = 1 << 19
_ROWS = 256
_SINK_COORDS = 8
_MAX_BITS = 8
_MIN_SLOTS = 2
_MIN_TOKENS = 2
_MIN_RATIO = 2
_DIMENSIONS = 3


def _teacher_dtype(compression: str) -> torch.dtype:
    if compression == "bf16":
        return torch.bfloat16
    if compression == "fp8":
        if not hasattr(torch, "float8_e4m3fn"):
            raise RuntimeError("SpecZip FP8 teachers require torch.float8_e4m3fn")
        return torch.float8_e4m3fn
    raise ValueError("teacher_compression must be 'bf16', 'fp8' or 'topk'")


def _check_teacher_options(compression: str, threshold: float, vocab: int) -> None:
    if compression != "topk":
        _teacher_dtype(compression)
        return
    if not 0 < threshold <= 1:
        raise ValueError("teacher_threshold must be in (0, 1]")
    if type(vocab) is not int or not 0 < vocab <= torch.iinfo(torch.int32).max:
        raise ValueError("topk requires a positive int32 teacher_vocab_size")


def _check_hs(hs: torch.Tensor, layout: tuple[int, int] | None) -> None:
    if (
        not isinstance(hs, torch.Tensor)
        or hs.dtype != torch.bfloat16
        or hs.ndim != _DIMENSIONS
        or hs.size(1) < _MIN_SLOTS
        or hs.size(2) == 0
        or (layout is not None and hs.shape[1:] != layout)
    ):
        raise ValueError(
            "SpecZip expects BF16 hidden_states [tokens, auxiliary+teacher, width]"
            f" with consistent layer order and shape, expected layout {layout}"
        )


def _silent_progress(_stage: str, _by_token: bool):
    return nullcontext()


def _chunks(
    batches: BatchSource, layout: tuple[int, int], progress: FitProgress, stage: str
) -> Iterator[torch.Tensor]:
    with progress(stage, True) as advance:
        for hs in batches():
            _check_hs(hs, layout)
            for chunk in hs.split(_ROWS):
                if not chunk.size(0):
                    continue
                if not torch.isfinite(chunk).all():
                    raise ValueError("Non-finite hidden states during calibration")
                yield chunk[:, :-1].flatten(1).cpu()
                if advance is not None:
                    advance(chunk.size(0))


def _sink_norm(x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    # Use the same FP64 escape decision on all backends, including Ascend.
    selected = x.index_select(1, coords).cpu()
    return torch.linalg.vector_norm(selected.double(), dim=1)


def _escape_rule(
    source: BatchSource, layout: tuple[int, int], fraction: float, progress: FitProgress
) -> tuple[torch.Tensor, float]:
    """Learn sink coordinates and the cutoff from this target's calibration data."""
    if not fraction:
        return torch.empty(0, dtype=torch.long), 0.0
    peaks = torch.zeros((layout[0] - 1) * layout[1])
    for x in _chunks(source, layout, progress, "PCA outlier dimensions"):
        peaks = torch.maximum(peaks, x.abs().amax(0))
    coords = peaks.argsort(descending=True, stable=True)[:_SINK_COORDS].contiguous()
    chunks = _chunks(source, layout, progress, "PCA outlier threshold")
    norms = torch.cat([_sink_norm(x, coords) for x in chunks])
    # Escape at most floor(fraction * N) calibration rows, including ties only
    # when the whole tied group fits. The cutoff also applies to future rows.
    rank = norms.numel() - math.floor(fraction * norms.numel())
    return coords, norms.kthvalue(rank).values.item()


def _pca(
    batches: BatchSource,
    layout: tuple[int, int],
    coords: torch.Tensor,
    threshold: float,
    progress: FitProgress,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Return FP64 means, ascending variances and corresponding basis columns."""
    width = (layout[0] - 1) * layout[1]
    total = torch.zeros(width, dtype=torch.float64)
    # A small pilot on a wide target should not need a D x D covariance.
    # Buffer at most two chunks, then switch to streaming FP64 moments.
    short_limit = min(2 * _ROWS, width // 4)
    buffered = []
    gram = None
    kept = escaped = 0
    for chunk in _chunks(batches, layout, progress, "PCA covariance"):
        if coords.numel():
            normal = _sink_norm(chunk, coords) <= threshold
            escaped += chunk.size(0) - int(normal.sum())
            x = chunk[normal].double()
        else:
            x = chunk.double()
        total.add_(x.sum(0))
        kept += x.size(0)
        if kept <= short_limit:
            buffered.append(x)
            continue
        if gram is None:
            gram = torch.zeros(width, width, dtype=torch.float64)
            for block in buffered:
                gram.addmm_(block.T, block)
            buffered.clear()
        gram.addmm_(x.T, x)
    if kept < _MIN_TOKENS:
        raise ValueError("SpecZip calibration needs at least two non-escaped tokens")
    mean = total / kept
    if gram is None:
        matrix = torch.cat(buffered).sub_(mean)
        with progress(f"PCA SVD ({kept} x {width})", False):
            _, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
        return mean, singular.flip(0).square() / kept, vh.flip(0).T, kept, escaped
    gram.div_(kept).addr_(mean, mean, alpha=-1)
    with progress(f"PCA eigendecomposition ({width} x {width})", False):
        values, vectors = torch.linalg.eigh(gram)
    return mean, values, vectors, kept, escaped


def tensor_sha256(tensors: dict[str, torch.Tensor]) -> str:
    """Hash the names, dtypes, shapes and exact bytes of a tensor mapping."""
    digest = hashlib.sha256()
    for name, value in sorted(tensors.items()):
        digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}:".encode())
        digest.update(value.cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def _tokens(sample: dict[str, torch.Tensor]) -> torch.Tensor:
    tokens = sample.get("token_ids")
    if (
        not isinstance(tokens, torch.Tensor)
        or tokens.ndim != 1
        or tokens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Expected one-dimensional int32 or int64 token_ids")
    return tokens.cpu().contiguous()


def _tensor(
    sample: dict[str, torch.Tensor],
    key: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> torch.Tensor:
    value = sample.get(key)
    if (
        not isinstance(value, torch.Tensor)
        or value.shape != shape
        or value.dtype != dtype
        or value.device.type != "cpu"
    ):
        raise ValueError(f"Invalid {key}, expected {shape} and {dtype} on CPU")
    return value


def _check_topk(
    sample: dict[str, torch.Tensor], length: int, vocab: int, threshold: float
) -> None:
    """Validate the original normalized sparse distribution, including its tail."""
    offsets = _tensor(sample, "speczip_teacher_offsets", (length + 1,), torch.long)
    entries = int(offsets[-1])
    ids = _tensor(sample, "speczip_teacher_ids", (entries,), torch.int32)
    probs = _tensor(sample, "speczip_teacher_probs", (entries,), torch.float32)
    tail = _tensor(sample, "speczip_teacher_tail", (length,), torch.float32)
    sizes = offsets.diff()
    if offsets[0] != 0 or (sizes < 1).any() or (sizes > vocab).any():
        raise ValueError("Invalid topk teacher offsets")
    if not ((tail >= 0) & (tail <= 1)).all():
        raise ValueError("Invalid topk teacher tail probabilities")

    # Batch by retained entries so one diffuse row doesn't force tiny batches
    # for all other rows. Also bound (row, token ID) keys to signed int32.
    max_rows = torch.iinfo(torch.int32).max // vocab
    bounds = offsets.tolist()
    start = 0
    while start < length:
        end = bisect_right(bounds, bounds[start] + _VALIDATION_ENTRIES) - 1
        stop = max(start + 1, min(end, start + max_rows))
        part = slice(bounds[start], bounds[stop])
        _check_topk_rows(
            ids[part],
            probs[part],
            tail[start:stop],
            sizes[start:stop],
            vocab,
            threshold,
        )
        start = stop


def _check_topk_rows(ids, probs, tail, sizes, vocab, threshold):
    if (ids < 0).any() or (ids >= vocab).any():
        raise ValueError("Invalid topk teacher vocabulary IDs")
    if not ((probs >= 0) & (probs <= 1)).all():
        raise ValueError("Invalid topk teacher probabilities")
    row = torch.repeat_interleave(sizes.int(), output_size=ids.numel())
    if ((row[1:] == row[:-1]) & (probs[1:] > probs[:-1])).any():
        raise ValueError("Expected topk teacher probabilities in descending order")
    # Sort the disposable keys in-place, without a permutation or a second
    # tensor of unique elements. Input tensors may be read-only mappings.
    keys = row.mul_(vocab).add_(ids).numpy()
    keys.sort()
    if (keys[1:] == keys[:-1]).any():
        raise ValueError("Duplicate topk teacher vocabulary IDs")
    mass = torch.segment_reduce(probs.double(), "sum", lengths=sizes)
    if ((mass + tail - 1).abs() > _MASS_TOLERANCE).any():
        raise ValueError("Invalid topk teacher probability sum")
    if (mass < threshold - _MASS_TOLERANCE).any():
        raise ValueError("Insufficient topk teacher probability coverage")
    if ((sizes == vocab) & (tail > _MASS_TOLERANCE)).any():
        raise ValueError("Unexpected topk teacher tail for full vocabulary")


def _teacher_chunks(
    sample: dict[str, torch.Tensor],
) -> Iterator[tuple[slice, torch.Tensor]]:
    """Apply FP8 scales in FP32 before rounding to BF16 on validation or copy."""
    teacher = sample.get("speczip_teacher")
    if teacher is None:
        return
    scales = sample.get(_TEACHER_SCALES)
    for start in range(0, len(teacher), _ROWS):
        part = slice(start, start + _ROWS)
        block = teacher[part]
        if scales is not None:
            block = dequantize_fp8_tensor(block, scales[part], dtype=torch.float32)
        yield part, block


@dataclass
class SpecZipCodec:
    """One reusable PCA codebook for a fixed verifier and ordered set of taps."""

    layout: tuple[int, int]
    mean: torch.Tensor
    basis: torch.Tensor
    bits: torch.Tensor
    step: torch.Tensor
    coords: torch.Tensor
    threshold: float
    ratio: float
    teacher_compression: str = "bf16"
    teacher_threshold: float = 0.999
    teacher_vocab_size: int = 0
    codec_id: torch.Tensor = field(init=False)
    levels: torch.Tensor = field(init=False, repr=False)
    _codes: CodeLayout = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._validate()
        # Packing stays on CPU even when the projection moves to an accelerator.
        self._codes = CodeLayout(self.bits.cpu())
        self.levels = (1 << self.bits).float()
        digest = bytes.fromhex(tensor_sha256(self._tensors()))
        self.codec_id = torch.tensor(list(digest), dtype=torch.uint8)

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        batches: BatchSource,
        *,
        ratio: float = 16.0,
        escape_fraction: float = 0.0012,
        teacher_compression: str = "bf16",
        teacher_threshold: float = 0.999,
        teacher_vocab_size: int = 0,
        progress: FitProgress = _silent_progress,
    ) -> SpecZipCodec:
        """Fit on a repeatable source of BF16 [T, taps + teacher, H] batches.

        Optional progress(stage, by_token) contexts can yield a token counter
        for streaming passes. Dense linear algebra only reports stage boundaries.
        """
        _check_teacher_options(
            teacher_compression, teacher_threshold, teacher_vocab_size
        )
        if not math.isfinite(ratio) or ratio < _MIN_RATIO:
            raise ValueError("SpecZip ratio must be finite and at least 2")
        if not 0 <= escape_fraction < 1:
            raise ValueError("escape_fraction must be in [0, 1)")
        first = next((hs for hs in batches() if hs.numel()), None)
        if first is None:
            raise ValueError("SpecZip requires nonempty calibration data")
        _check_hs(first, None)
        layout = (first.size(1), first.size(2))
        del first
        coords, threshold = _escape_rule(batches, layout, escape_fraction, progress)
        mean, values, vectors, kept, escaped = _pca(
            batches, layout, coords, threshold, progress
        )

        # Charge the BF16 escape rows and their int64 token indices to the
        # auxiliary budget. Teacher and token IDs are accounted for separately.
        raw_bits = 16 * mean.numel()
        available = raw_bits * (kept + escaped) / ratio - escaped * (raw_bits + 64)
        budget = math.floor(available / kept)
        if budget < 1:
            raise ValueError("No bits left for PCA codes. Reduce ratio or escape rate.")
        # Avoid exceeding the target with padding, except for sub-byte toy rows.
        if budget >= _MAX_BITS:
            budget -= budget % _MAX_BITS
        values = values.flip(0).clamp_min_(0)
        # Null-space roundoff must not consume the remaining budget on low-rank
        # data, e.g. when the calibration sample is smaller than the tap width.
        values[values <= values[0] * torch.finfo(values.dtype).eps * values.numel()] = 0
        with progress("SpecZip bit allocation", False):
            bits = allocate_bits(values, budget)
        keep = bits > 0
        retained = keep.nonzero().flatten()
        basis = vectors.index_select(1, values.numel() - 1 - retained)
        bits = bits[keep]
        step = 6 * values[keep].sqrt() / (1 << bits)
        return cls(
            layout,
            mean.float(),
            basis.float().contiguous(),
            bits,
            step.float(),
            coords,
            threshold,
            ratio,
            teacher_compression,
            teacher_threshold,
            teacher_vocab_size,
        )

    def _tensors(self) -> dict[str, torch.Tensor]:
        version = _TEACHER_VERSIONS[self.teacher_compression]
        data = {
            "layout": torch.tensor(self.layout, dtype=torch.long),
            "version": torch.tensor([version], dtype=torch.long),
            "threshold": torch.tensor([self.threshold], dtype=torch.float64),
            "ratio": torch.tensor([self.ratio], dtype=torch.float64),
            "mean": self.mean,
            "basis": self.basis,
            "bits": self.bits,
            "step": self.step,
            "coords": self.coords,
        }
        if self.teacher_compression == "topk":
            data["teacher_threshold"] = torch.tensor(
                [self.teacher_threshold], dtype=torch.float64
            )
            data["teacher_vocab_size"] = torch.tensor(
                [self.teacher_vocab_size], dtype=torch.long
            )
        return data

    def _validate(self) -> None:
        _check_teacher_options(
            self.teacher_compression, self.teacher_threshold, self.teacher_vocab_size
        )
        slots, width = self.layout
        size = (slots - 1) * width
        k = self.bits.numel()
        if (
            slots < _MIN_SLOTS
            or width < 1
            or k > size
            or self.bits.dtype != torch.long
            or self.bits.shape != (k,)
            or (self.bits < 1).any()
            or (self.bits > _MAX_BITS).any()
            or self.coords.dtype != torch.long
            or self.coords.ndim != 1
            or (self.coords < 0).any()
            or (self.coords >= size).any()
            or self.coords.numel() > _SINK_COORDS
            or not math.isfinite(self.threshold)
            or self.threshold < 0
            or not math.isfinite(self.ratio)
            or self.ratio < _MIN_RATIO
        ):
            raise ValueError("Invalid SpecZip codebook layout, bits or escape rule")
        for tensor, shape in (
            (self.mean, (size,)),
            (self.basis, (size, k)),
            (self.step, (k,)),
        ):
            if tensor.dtype != torch.float32 or tensor.shape != shape:
                raise ValueError("Invalid SpecZip basis, mean or quantizer shape")
            if not all(torch.isfinite(part).all() for part in tensor.split(_ROWS)):
                raise ValueError("Non-finite SpecZip codebook")
        if not (self.step > 0).all():
            raise ValueError("SpecZip quantization steps must be positive")

    def save(self, path: str | Path) -> None:
        """Store a versioned codebook once per cache, outside the hs_* namespace."""
        save_file({**self._tensors(), "codec_id": self.codec_id}, str(path))

    @classmethod
    def load(cls, path: str | Path) -> SpecZipCodec:
        data = load_file(str(path))
        try:
            version = _tensor(data, "version", (1,), torch.long).item()
            mode = next((k for k, v in _TEACHER_VERSIONS.items() if v == version), None)
            if mode is None:
                raise ValueError("Unsupported SpecZip codebook version")
            options = {}
            if mode == "topk":
                options["teacher_threshold"] = _tensor(
                    data, "teacher_threshold", (1,), torch.float64
                ).item()
                options["teacher_vocab_size"] = _tensor(
                    data, "teacher_vocab_size", (1,), torch.long
                ).item()
            codec = cls(
                tuple(data["layout"].tolist()),
                data["mean"],
                data["basis"],
                data["bits"],
                data["step"],
                data["coords"],
                data["threshold"].item(),
                data["ratio"].item(),
                teacher_compression=mode,
                **options,
            )
            if not torch.equal(codec.codec_id, data["codec_id"]):
                raise ValueError("SpecZip codebook fingerprint mismatch")
        except (KeyError, TypeError, RuntimeError) as exc:
            raise ValueError(f"Invalid SpecZip codebook at {path}") from exc
        return codec

    def _projection(self, device: str | torch.device | None):
        if device is None:
            return self.mean, self.basis, self.step, self.levels
        return (
            self.mean.to(device),
            self.basis.to(device),
            self.step.to(device),
            self.levels.to(device),
        )

    def to(self, device: str | torch.device) -> SpecZipCodec:
        """Place FP32 projection tensors once, before sharing across writers."""
        self.mean, self.basis, self.step, self.levels = self._projection(device)
        return self

    def _encode_teacher(
        self,
        teacher: torch.Tensor,
        teacher_projector: TeacherProjector | None = None,
    ) -> dict[str, torch.Tensor]:
        if self.teacher_compression == "topk":
            if teacher_projector is None:
                raise ValueError(
                    "SpecZip topk requires a teacher_projector or a "
                    "prepacked response from a topk producer"
                )
            vocab = self.teacher_vocab_size
            if (
                getattr(teacher_projector, "vocab_size", vocab) != vocab
                or getattr(teacher_projector, "hidden_size", self.layout[1])
                != self.layout[1]
            ):
                raise ValueError("Teacher projector dimensions disagree with the codec")
            packed = teacher_projector(teacher, self.teacher_threshold)
            if packed.keys() != set(_TOPK_FIELDS):
                raise ValueError("Unexpected fields from topk teacher projector")
            _check_topk(packed, len(teacher), vocab, self.teacher_threshold)
            return packed
        teacher = teacher.cpu()
        if self.teacher_compression == "bf16":
            return {
                "speczip_teacher": teacher.clone(memory_format=torch.contiguous_format)
            }
        # Bound FP32 scratch memory even for long sequences.
        values = torch.empty(
            teacher.shape, dtype=_teacher_dtype(self.teacher_compression)
        )
        scales = torch.empty(len(teacher), 1, dtype=torch.float32)
        for start in range(0, len(teacher), _ROWS):
            part = slice(start, start + _ROWS)
            values[part], scales[part] = quantize_tensor_to_fp8(teacher[part])
        return {"speczip_teacher": values, _TEACHER_SCALES: scales}

    @torch.no_grad()
    def encode(
        self,
        sample: dict[str, torch.Tensor],
        *,
        device: str | torch.device | None = None,
        teacher_projector: TeacherProjector | None = None,
    ) -> dict[str, torch.Tensor]:
        """Pack only ordinary auxiliary rows. The persisted tensors live on CPU."""
        tokens = _tokens(sample)
        hs = sample.get("hidden_states")
        if hs is None or "hidden_states_scales" in sample:
            raise ValueError("SpecZip requires raw BF16 hidden_states")
        _check_hs(hs, self.layout)
        if hs.size(0) != tokens.numel():
            raise ValueError("Hidden states and token_ids have different lengths")
        mean, basis, step, levels = self._projection(device)
        # For resident batches transfer only the sink coordinates, teacher,
        # exceptional rows and quantized codes. Ascend gather uses int32.
        coords = self.coords.to(device=hs.device, dtype=torch.int32, non_blocking=True)
        indices, rows, codes = [], [], []
        half_levels, max_code = levels * 0.5, levels - 1
        valid = []
        for start in range(0, len(tokens), _ROWS):
            chunk = hs[start : start + _ROWS]
            valid.append(torch.isfinite(chunk).all())
            x = chunk[:, :-1].flatten(1)
            if coords.numel():
                escape = _sink_norm(x, coords) > self.threshold
                if escape.any():
                    escaped = escape.nonzero().flatten()
                    indices.append(escaped + start)
                    take = escaped.to(device=x.device, dtype=torch.int32)
                    rows.append(x.index_select(0, take).cpu())
                    if len(escaped) == len(x):
                        continue
                    keep = (~escape).nonzero().flatten()
                    x = x.index_select(0, keep.to(device=x.device, dtype=torch.int32))
            if not self.bits.numel():
                codes.append(torch.empty(len(x), self.row_bytes, dtype=torch.uint8))
                continue
            if x.device != mean.device:
                # Send BF16 rows, then promote to FP32 on the destination.
                x = x.contiguous().to(mean.device, non_blocking=True)
            # 2**b equal-width bins over [-3*sigma, 3*sigma], clipped tails.
            with torch.autocast(device_type=mean.device.type, enabled=False):
                projected = (x.float() - mean) @ basis
                scaled = (projected / step + half_levels).floor().clamp_min_(0)
                quantized = torch.minimum(scaled, max_code).to(torch.uint8)
            # Bounded D2H transfer. All bit operations and scatter stay on CPU.
            codes.append(self._codes.pack(quantized.cpu()))
        if valid and not torch.stack(valid).all():
            raise ValueError("SpecZip cannot encode non-finite hidden states")
        return {
            "speczip_id": self.codec_id.clone(),
            "token_ids": tokens.clone(),
            **self._encode_teacher(hs[:, -1], teacher_projector),
            "speczip_codes": torch.cat(codes)
            if codes
            else torch.empty(0, self.row_bytes, dtype=torch.uint8),
            "speczip_indices": torch.cat(indices)
            if indices
            else torch.empty(0, dtype=torch.long),
            "speczip_rows": torch.cat(rows)
            if rows
            else torch.empty(0, self.mean.numel(), dtype=torch.bfloat16),
        }

    @property
    def row_bytes(self) -> int:
        return self._codes.row_bytes

    def _check_payload(self, sample: dict[str, torch.Tensor], length: int) -> None:
        fingerprint = sample.get("speczip_id")
        if (
            not isinstance(fingerprint, torch.Tensor)
            or fingerprint.dtype != torch.uint8
            or not torch.equal(self.codec_id, fingerprint)
            or "hidden_states" in sample
        ):
            raise ValueError("Missing or mismatched SpecZip codebook ID")
        indices = sample.get("speczip_indices")
        if (
            not isinstance(indices, torch.Tensor)
            or indices.dtype != torch.long
            or indices.ndim != 1
            or (indices < 0).any()
            or (indices >= length).any()
            or (indices[1:] <= indices[:-1]).any()
        ):
            raise ValueError("Invalid SpecZip escape indices")
        count = len(indices)
        _tensor(sample, "speczip_codes", (length - count, self.row_bytes), torch.uint8)
        _tensor(sample, "speczip_rows", (count, self.mean.numel()), torch.bfloat16)
        if self.teacher_compression == "topk":
            if "speczip_teacher" in sample or _TEACHER_SCALES in sample:
                raise ValueError("Unexpected dense teacher in topk SpecZip cache")
            _check_topk(sample, length, self.teacher_vocab_size, self.teacher_threshold)
            return
        if any(key in sample for key in _TOPK_FIELDS):
            raise ValueError("Unexpected topk teacher in dense SpecZip cache")
        _tensor(
            sample,
            "speczip_teacher",
            (length, self.layout[1]),
            _teacher_dtype(self.teacher_compression),
        )
        if self.teacher_compression == "fp8":
            scales = sample.get(_TEACHER_SCALES)
            if (
                not isinstance(scales, torch.Tensor)
                or scales.dtype != torch.float32
                or scales.shape != (length, 1)
                or not torch.isfinite(scales).all()
                or (scales <= 0).any()
            ):
                raise ValueError("Invalid SpecZip FP8 teacher scales")
        elif _TEACHER_SCALES in sample:
            raise ValueError("Unexpected teacher scales in BF16 SpecZip cache")

    @torch.no_grad()
    def prepare_for_cache(
        self,
        sample: dict[str, torch.Tensor],
        tokens: list[int],
        *,
        allow_prefix: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Validate packed vLLM output and trim a causal prefix without PCA decode.

        Ordinary and escaped rows use separate streams. Check the entire response
        before shortening it, just as for the uncompressed multimodal path.
        """
        ids = _tokens(sample)
        n = len(tokens)
        if (not allow_prefix and len(ids) != n) or ids[:n].tolist() != tokens:
            raise ValueError("SpecZip token IDs do not match the requested tokens")
        prefix = self._checked_prefix(sample, ids, n)
        if prefix is sample:
            return sample
        # Persist independent tensors, never views of the full response.
        return {key: value.clone() for key, value in prefix.items()}

    def _checked_prefix(
        self, sample: dict[str, torch.Tensor], ids: torch.Tensor, n: int
    ) -> dict[str, torch.Tensor]:
        """Check the full packed payload and return views for the first n tokens."""
        self._check_payload(sample, len(ids))
        indices = sample["speczip_indices"]
        rows = sample["speczip_rows"]
        codes = sample["speczip_codes"]
        self._codes.check_padding(codes)
        if not all(torch.isfinite(chunk).all() for chunk in rows.split(_ROWS)):
            raise ValueError("Non-finite SpecZip escape rows")
        for _, block in _teacher_chunks(sample):
            if not torch.isfinite(block.bfloat16()).all():
                raise ValueError("Non-finite SpecZip teacher")
        if n == len(ids):
            return sample

        escaped = int((indices < n).sum())
        prefix = {
            "token_ids": ids[:n],
            "speczip_id": self.codec_id,
            "speczip_indices": indices[:escaped],
            "speczip_rows": rows[:escaped],
            "speczip_codes": codes[: n - escaped],
        }
        if self.teacher_compression == "topk":
            offsets = sample["speczip_teacher_offsets"][: n + 1]
            entries = int(offsets[-1])
            prefix["speczip_teacher_offsets"] = offsets
            prefix["speczip_teacher_tail"] = sample["speczip_teacher_tail"][:n]
            for key in ("speczip_teacher_ids", "speczip_teacher_probs"):
                prefix[key] = sample[key][:entries]
            return prefix
        prefix["speczip_teacher"] = sample["speczip_teacher"][:n]
        if _TEACHER_SCALES in sample:
            prefix[_TEACHER_SCALES] = sample[_TEACHER_SCALES][:n]
        return prefix

    @torch.no_grad()
    def decode(
        self, sample: dict[str, torch.Tensor], *, max_tokens: int | None = None
    ) -> dict[str, torch.Tensor]:
        """Restore auxiliary taps and their teacher for at most max_tokens rows."""
        if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 0):
            raise ValueError("max_tokens must be a non-negative integer or None")
        tokens = _tokens(sample)
        if max_tokens is not None and max_tokens < len(tokens):
            prefix = self._checked_prefix(sample, tokens, max_tokens)
            tokens = prefix["token_ids"]
        else:
            self._check_payload(sample, len(tokens))
            prefix = sample
        indices = prefix["speczip_indices"]
        slots, width = self.layout
        sparse = self.teacher_compression == "topk"
        out = torch.empty(len(tokens), slots - int(sparse), width, dtype=torch.bfloat16)
        for part, block in _teacher_chunks(prefix):
            out[part, -1] = block
        aux = out[:, : slots - 1].flatten(1)
        aux[indices] = prefix["speczip_rows"]
        ordinary = torch.ones(len(tokens), dtype=torch.bool)
        ordinary[indices] = False
        positions = ordinary.nonzero().flatten()
        center = (self.levels - 1) * 0.5
        if not self.bits.numel():
            aux[positions] = self.mean.to(out)
            positions = positions[:0]
        for start in range(0, len(positions), _ROWS):
            selected = positions[start : start + _ROWS]
            # Keep the full decode's GEMM shape even at a prefix boundary.
            # Only the last block can include extra ordinary rows.
            packed = sample["speczip_codes"][start : start + _ROWS]
            codes = self._codes.unpack(packed)
            codes = codes.to(self.mean.device, non_blocking=True)
            with torch.autocast(device_type=self.mean.device.type, enabled=False):
                coeffs = (codes.float() - center) * self.step
                restored = torch.addmm(self.mean, coeffs, self.basis.T)
            aux[selected] = restored[: len(selected)].bfloat16().cpu()
        if not all(torch.isfinite(chunk).all() for chunk in out.split(_ROWS)):
            raise ValueError("Non-finite decoded SpecZip hidden states")
        decoded = {"token_ids": tokens, "hidden_states": out}
        if sparse:
            decoded.update({key: prefix[key] for key in _TOPK_FIELDS})
            decoded["speczip_teacher_vocab_size"] = torch.tensor(
                self.teacher_vocab_size, dtype=torch.long
            )
        return decoded
