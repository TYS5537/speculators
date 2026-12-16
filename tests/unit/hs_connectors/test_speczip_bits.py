"""Rate allocation and binary format checks for SpecZip."""

import itertools

import pytest
import torch
from hs_connectors.speczip_bits import (
    CodeLayout,
    allocate_bits,
    pack_codes,
    unpack_codes,
)


@pytest.mark.parametrize("budget", [0, 1, 2, 5, 11, 24, 25, 500])
def test_integer_allocation_minimizes_residual_variance(budget):
    variances = torch.tensor([1.0, 0.0, 0.032, 4.5])
    bits = allocate_bits(variances, budget)
    assert bits.dtype == torch.int64
    assert bits.device == variances.device
    assert bits[1] == 0
    assert bits.sum() == min(budget, 24)
    assert ((bits >= 0) & (bits <= 8)).all()
    # Exhaustively check all legal assignments on the three active directions.
    options = torch.tensor(list(itertools.product(range(9), repeat=3)))
    feasible = options[options.sum(dim=1) <= budget]
    errors = (variances[variances > 0] * 0.25**feasible).sum(dim=1)
    torch.testing.assert_close((variances * 0.25**bits).sum(), errors.min())


def test_allocation_ties_prefer_breadth_then_index():
    variances = torch.tensor([4.0, 1.0, 1.0])
    assert allocate_bits(variances, 2).tolist() == [1, 1, 0]
    assert allocate_bits(variances, 3).tolist() == [1, 1, 1]
    assert allocate_bits(torch.zeros(2), 10).tolist() == [0, 0]
    assert allocate_bits(torch.empty(0), 10).tolist() == []


@pytest.mark.parametrize("budget", [-1, False, 0.5])
def test_invalid_budget(budget):
    with pytest.raises(ValueError, match="budget"):
        allocate_bits(torch.ones(2), budget)


@pytest.mark.parametrize("values", [[-1], [float("nan")], [float("inf")], [[1]]])
def test_invalid_variances(values):
    with pytest.raises(ValueError, match="variances"):
        allocate_bits(torch.tensor(values), 5)


@pytest.mark.parametrize(
    "widths",
    [
        list(range(9)),
        [7, 8, 0, 1, 0],
        [1] * 17,
        [8, 8, 8],
        [0, 0],
        [],
        [4, 6, 7, 3, 0, 1, 5, 8, 2] * 29,
    ],
)
@pytest.mark.parametrize("n_tokens", [0, 1, 7])
def test_matches_reference_bit_stream(widths, n_tokens):
    bits = torch.tensor(widths, dtype=torch.uint8)
    random_bytes = torch.randint(
        256, (len(widths), n_tokens), generator=torch.Generator().manual_seed(15)
    )
    codes = (random_bytes.T & ((1 << bits.long()) - 1)).to(torch.uint8)
    packed = pack_codes(codes, bits)
    n_bytes = (sum(widths) + 7) // 8
    assert packed.shape == (n_tokens, n_bytes)
    assert packed.dtype == torch.uint8
    assert packed.is_contiguous()
    for row, encoded in zip(codes.tolist(), packed.tolist(), strict=True):
        stream = 0
        for value, width in zip(reversed(row), reversed(widths), strict=True):
            stream = (stream << width) | value
        assert bytes(encoded) == stream.to_bytes(n_bytes, "little")
    torch.testing.assert_close(CodeLayout(bits).unpack(packed), codes)
    torch.testing.assert_close(unpack_codes(packed, bits), codes.long())


def test_all_8_bit_values_at_unaligned_offset():
    bits = torch.tensor([1, 8, 7])
    values = torch.arange(256)
    codes = torch.stack((values % 2, values, 127 - values % 128), dim=1)
    packed = pack_codes(codes, bits)
    assert packed.shape == (256, 2)
    torch.testing.assert_close(unpack_codes(packed, bits), codes)


@pytest.mark.parametrize("bits", [torch.tensor(x) for x in ([-1], [9], [1.5], [[1]])])
def test_invalid_layout(bits):
    with pytest.raises(ValueError, match="bit widths"):
        pack_codes(torch.zeros((1, 1), dtype=torch.int32), bits)
    with pytest.raises(ValueError, match="bit widths"):
        unpack_codes(torch.zeros((1, 1), dtype=torch.uint8), bits)


@pytest.mark.parametrize(
    "codes", [[[-1, 0, 1]], [[0, 1, 1]], [[8, 0, 1]], [[0, 0, 256]], [[2**32, 0, 1]]]
)
def test_rejects_values_outside_code_range(codes):
    with pytest.raises(ValueError, match="assigned bit width"):
        pack_codes(torch.tensor(codes), torch.tensor([3, 0, 8]))


def test_bad_shapes_types_and_padding():
    bits = torch.tensor([7, 8])
    with pytest.raises(ValueError, match="one code"):
        pack_codes(torch.ones(2, 1, dtype=torch.int32), bits)
    with pytest.raises(ValueError, match="integers"):
        pack_codes(torch.ones(1, 2), bits)
    with pytest.raises(ValueError, match="uint8"):
        unpack_codes(torch.ones(1, 2, dtype=torch.int32), bits)
    with pytest.raises(ValueError, match="byte width"):
        unpack_codes(torch.ones(2, 1, dtype=torch.uint8), bits)
    with pytest.raises(ValueError, match="padding"):
        unpack_codes(torch.tensor([[0, 128]], dtype=torch.uint8), bits)
