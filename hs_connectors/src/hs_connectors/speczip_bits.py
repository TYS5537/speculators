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


class CodeLayout:
    """Precomputed offsets and masks for row-aligned little-endian codes."""

    def __init__(self, bits: torch.Tensor):
        if bits.ndim != 1 or bits.dtype not in _INT_DTYPES:
            raise ValueError("SpecZip bit widths must be a vector of integers")
        if ((bits < 0) | (bits > _BYTE_BITS)).any():
            raise ValueError("SpecZip bit widths must be in [0, 8]")
        widths = bits.int()
        starts = widths.cumsum(dim=0) - widths
        total = int(widths.sum().item())
        self.row_bytes = (total + 7) // _BYTE_BITS
        self.tail_bits = total % _BYTE_BITS
        self.low = starts // _BYTE_BITS
        self.high = self.low + 1
        self.shifts = (starts % _BYTE_BITS).int()
        self.masks = (1 << widths) - 1

    def pack(self, codes: torch.Tensor) -> torch.Tensor:
        if codes.ndim != _MATRIX_NDIM or codes.shape[1] != self.masks.numel():
            raise ValueError("Expected one code per token and PCA direction")
        if codes.dtype not in _INT_DTYPES:
            raise ValueError("SpecZip codes must be integers")
        if (codes.dtype != torch.uint8 and (codes < 0).any()) or (
            codes > self.masks
        ).any():
            raise ValueError("SpecZip code does not fit its assigned bit width")

        # Each field spans at most two bytes. Adding non-overlapping bit fields
        # is equivalent to OR. Two guard bytes also cover trailing zero widths.
        output = codes.new_zeros(
            (codes.shape[0], self.row_bytes + 2), dtype=torch.int32
        )
        shifted = codes.int() << self.shifts
        output.index_add_(1, self.low, shifted & 0xFF)
        output.index_add_(1, self.high, shifted >> _BYTE_BITS)
        return output[:, : self.row_bytes].to(torch.uint8).contiguous()

    def check_padding(self, packed: torch.Tensor) -> None:
        if self.tail_bits and (packed[:, -1] >> self.tail_bits).any():
            raise ValueError("Nonzero padding in packed SpecZip codes")

    def unpack(
        self, packed: torch.Tensor, *, dtype: torch.dtype = torch.uint8
    ) -> torch.Tensor:
        if packed.ndim != _MATRIX_NDIM or packed.dtype != torch.uint8:
            raise ValueError("Expected a matrix of packed uint8 SpecZip codes")
        if packed.shape[1] != self.row_bytes:
            raise ValueError("Unexpected byte width for packed SpecZip codes")
        self.check_padding(packed)

        # Reuse one private int32 buffer for the two-byte fields and shifts.
        padded = pad(packed, (0, 2))
        words = padded.index_select(1, self.high).int()
        words <<= _BYTE_BITS
        words |= padded.index_select(1, self.low)
        words >>= self.shifts
        words &= self.masks
        return words.to(dtype)


def pack_codes(codes: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """Pack [tokens, directions] integers into a little-endian byte stream."""
    return CodeLayout(bits.to(codes.device)).pack(codes)


def unpack_codes(packed: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """Recover [tokens, directions] int64 codes, including zero-width fields."""
    return CodeLayout(bits.to(packed.device)).unpack(packed, dtype=torch.int64)
