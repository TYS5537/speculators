"""Optional single-token softmax and exponential-race sampling for LEAGLE.

Proposal and rejection sampling must use the same FP32 distribution. Only
the draft draw is fused here. Its RNG stream may differ from multinomial.
"""

import logging
from functools import cache

import torch

try:
    import triton
    import triton.language as tl
except (ImportError, OSError):
    triton = None

_logger = logging.getLogger(__name__)
_failed = set()
_launch_errors = (RuntimeError, ImportError)
_tile = 2048
_max_tiles = 1024

if triton is not None:
    try:
        from triton.errors import TritonError
    except ImportError:
        pass
    else:
        _launch_errors = (*_launch_errors, TritonError)

    @triton.jit
    def _tile_stats(x, stats, temp, width, tiles: tl.constexpr, block: tl.constexpr):
        pid = tl.program_id(0)
        idx = pid * block + tl.arange(0, block)
        a = tl.load(x + idx, mask=idx < width, other=-float("inf")).to(tl.float32)
        m = tl.max(a, axis=0)
        # Entire tiles can be masked out by dense candidate reranking.
        center = tl.where(m == -float("inf"), 0.0, m)
        total = tl.sum(tl.exp((a - center) / temp), axis=0)
        tl.store(stats + pid, m)
        tl.store(stats + tiles + pid, total)

    @triton.jit
    def _normalize_race(
        x,
        stats,
        noise,
        out,
        temp,
        width,
        tiles: tl.constexpr,
        padded_tiles: tl.constexpr,
        block: tl.constexpr,
    ):
        # Each tile merges the small vector of statistics. For a 151,936-token
        # vocabulary there are 75 pairs, avoiding a separate reduction launch.
        tile_ids = tl.arange(0, padded_tiles)
        m = tl.load(stats + tile_ids, mask=tile_ids < tiles, other=-float("inf"))
        total = tl.load(stats + tiles + tile_ids, mask=tile_ids < tiles, other=0.0)
        center = tl.max(m, axis=0)
        denom = tl.sum(total * tl.exp((m - center) / temp), axis=0)

        idx = tl.program_id(0) * block + tl.arange(0, block)
        valid = idx < width
        a = tl.load(x + idx, mask=valid, other=-float("inf")).to(tl.float32)
        q = tl.exp((a - center) / temp) / denom
        e = tl.load(noise + idx, mask=valid, other=1.0)
        tl.store(out + idx, q, mask=valid)
        # For independent unit exponentials E_i, E_i / q_i has rate q_i.
        # The largest q_i / E_i therefore samples the row with weights q.
        tl.store(noise + idx, tl.where(q > 0, q / e, 0.0), mask=valid)


@cache
def _warn_missing_triton(device_type):
    _logger.warning(
        "Triton unavailable on %s, using PyTorch for draft sampling", device_type
    )


def _can_fuse(scores, temperature, out):
    if scores.device.type not in ("npu", "cuda"):
        return False
    if triton is None:
        _warn_missing_triton(scores.device.type)
        return False
    fp32 = torch.finfo(torch.float32)
    return (
        not torch.is_grad_enabled()
        and fp32.tiny <= temperature <= fp32.max
        and scores.shape[:-1] == (1, 1)
        and 0 < scores.shape[-1] <= _tile * _max_tiles
        and scores.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and out.dtype == torch.float32
        and out.shape == scores.shape
        and out.device == scores.device
        and scores.is_contiguous()
        and out.is_contiguous()
        and torch.get_device_module(scores.device).current_device()
        == scores.device.index
    )


def _sample(scores, temperature, out):
    width = scores.shape[-1]
    tiles = (width + _tile - 1) // _tile
    stats = out.new_empty(2 * tiles)
    _tile_stats[(tiles,)](scores, stats, temperature, width, tiles, _tile)
    noise = torch.empty_like(out).exponential_()
    _normalize_race[(tiles,)](
        scores,
        stats,
        noise,
        out,
        temperature,
        width,
        tiles,
        triton.next_power_of_2(tiles),
        _tile,
    )
    return noise.argmax(dim=-1)


def fused_sample(scores, temperature, out):
    """Write q to out and return token IDs, or None to use standard sampling."""
    key = (scores.device, scores.dtype, scores.shape[-1])
    if key in _failed or not _can_fuse(scores, temperature, out):
        return None
    try:
        return _sample(scores, float(temperature), out)
    except torch.OutOfMemoryError:
        raise
    except _launch_errors as exc:
        _failed.add(key)
        _logger.warning(
            "Fused sampling unavailable for %s, using PyTorch: %s", key, exc
        )
        return None
