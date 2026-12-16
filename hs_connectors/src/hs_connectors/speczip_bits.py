"""Integer reverse water-filling and fixed-length SpecZip token codes."""

import torch
from torch.nn.functional import pad

_BYTE_BITS = 8
_MATRIX_NDIM = 2
_INT_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def allocate_bits(variances: torch.Tensor, budget: int) -> torch.Tensor:
    """Assign up to eight bits per positive-variance PCA direction.

    In the Gaussian rate-distortion model direction i has residual variance
    v[i] * 4**(-b) after b bits. Its next bit removes 3/4 of that residual.
    Ranking the marginal gains thus gives the optimal integer allocation for
    this model. Break ties in favor of fewer bits, then lower component index.
    """
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError("SpecZip bit budget must be a nonnegative integer")
    if variances.ndim != 1 or variances.is_complex():
        raise ValueError("Expected a vector of real PCA variances")
    if not torch.isfinite(variances).all() or (variances < 0).any():
        raise ValueError("PCA variances must be finite and nonnegative")

    positive = variances > 0
    bits = torch.zeros_like(variances, dtype=torch.int64)
    if not budget or not positive.any():
        return bits

    # Fit once per codec. Use log space so very small variances do not
    # underflow and only expand the calibration spectrum, never token data.
    log_var = variances[positive].double().log2()
    levels = torch.arange(_BYTE_BITS, device=variances.device)
    gains = log_var[None, :] - 2 * levels[:, None]
    ranking = gains.flatten().argsort(descending=True, stable=True)
    chosen = ranking[:budget] % log_var.numel()
    bits[positive] = torch.bincount(chosen, minlength=log_var.numel())
    return bits


def _layout(
    bits: torch.Tensor, device: torch.device
) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
    if bits.ndim != 1 or bits.dtype not in _INT_DTYPES:
        raise ValueError("SpecZip bit widths must be a vector of integers")
    if ((bits < 0) | (bits > _BYTE_BITS)).any():
        raise ValueError("SpecZip bit widths must be in [0, 8]")
    widths = bits.to(device=device, dtype=torch.int32)
    starts = widths.cumsum(dim=0) - widths
    total = int(widths.sum().item())
    offsets = (starts % _BYTE_BITS).int()
    return total, starts // _BYTE_BITS, offsets, (1 << widths) - 1


def pack_codes(codes: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """Pack [tokens, directions] integers into a little-endian byte stream.

    Every row starts at a byte boundary. Each field stores its low bits first
    and follows the previous field with no gap. Unused high bits are zero.
    """
    if codes.ndim != _MATRIX_NDIM or codes.shape[1] != bits.numel():
        raise ValueError("Expected one code per token and PCA direction")
    if codes.dtype not in _INT_DTYPES:
        raise ValueError("SpecZip codes must be integers")
    total, indices, shifts, masks = _layout(bits, codes.device)
    if ((codes < 0) | (codes > masks)).any():
        raise ValueError("SpecZip code does not fit its assigned bit width")

    # Each field spans at most two bytes. Adding non-overlapping bit fields
    # is equivalent to OR. Two guard bytes also cover trailing zero widths.
    size = (total + 7) // _BYTE_BITS
    output = codes.new_zeros((codes.shape[0], size + 2), dtype=torch.int32)
    shifted = codes.int() << shifts
    output.index_add_(1, indices, shifted & 0xFF)
    output.index_add_(1, indices + 1, shifted >> _BYTE_BITS)
    return output[:, :size].to(torch.uint8).contiguous()


def unpack_codes(packed: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """Recover [tokens, directions] int64 codes, including zero-width fields."""
    if packed.ndim != _MATRIX_NDIM or packed.dtype != torch.uint8:
        raise ValueError("Expected a matrix of packed uint8 SpecZip codes")
    total, indices, shifts, masks = _layout(bits, packed.device)
    if packed.shape[1] != (total + 7) // _BYTE_BITS:
        raise ValueError("Unexpected byte width for packed SpecZip codes")
    used = total % _BYTE_BITS
    if used and (packed[:, -1] >> used).any():
        raise ValueError("Nonzero padding in packed SpecZip codes")

    padded = pad(packed, (0, 2))
    low = padded.index_select(1, indices).int()
    high = padded.index_select(1, indices + 1).int()
    words = low | (high << _BYTE_BITS)
    return ((words >> shifts) & masks).long()
