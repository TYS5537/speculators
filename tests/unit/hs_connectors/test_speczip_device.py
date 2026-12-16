"""Check both host-backed and accelerator-resident SpecZip inputs."""

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from hs_connectors.speczip import SpecZipCodec


def _fixture(teacher):
    # Exact powers of two and a permutation keep comparisons unambiguous even
    # on devices whose FP32 matrix multiplication uses reduced input precision.
    codec = SpecZipCodec(
        layout=(3, 8),
        mean=torch.full((16,), 0.125),
        basis=torch.eye(16).roll(1, dims=1),
        bits=torch.arange(1, 9).repeat(2),
        step=torch.full((16,), 0.25),
        coords=torch.tensor([0, 1]),
        threshold=10,
        ratio=2,
        teacher_compression=teacher,
    )
    rng = torch.Generator().manual_seed(520)
    hs = torch.randint(-8, 9, (521, 3, 8), generator=rng).bfloat16() / 4
    hs[0, 0, 0] = 64  # Mixed rows followed by a whole chunk of escapes.
    hs[256:512, 0, 1] = -128
    return codec, {"hidden_states": hs, "token_ids": torch.arange(len(hs))}


def _assert_same_bytes(actual, expected):
    assert actual.keys() == expected.keys()
    for key, tensor in actual.items():
        assert tensor.device.type == "cpu"
        assert tensor.dtype == expected[key].dtype
        # Direct FP8 equality tests are unavailable on some CPU builds.
        assert torch.equal(tensor.view(torch.uint8), expected[key].view(torch.uint8))


@pytest.mark.parametrize("teacher", ["bf16", "fp8"])
def test_shared_cpu_codec_is_read_only_across_writers(teacher):
    codec, sample = _fixture(teacher)
    codec.to("cpu")
    basis = codec.basis
    expected = codec.encode(sample)
    assert expected["speczip_indices"].tolist() == [0, *range(256, 512)]

    def round_trip():
        with torch.autocast("cpu", dtype=torch.bfloat16):
            packed = codec.encode(sample, device="cpu")
            _assert_same_bytes(packed, expected)
            return codec.decode(packed)

    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = [pool.submit(round_trip) for _ in range(2)]
    assert codec.basis is basis
    for result in outputs:
        restored = result.result()
        _assert_same_bytes(restored, codec.decode(expected))
        hs = restored["hidden_states"]
        ids = expected["speczip_indices"]
        assert torch.equal(hs[ids, :-1], sample["hidden_states"][ids, :-1])
        if teacher == "bf16":
            assert torch.equal(hs[:, -1], sample["hidden_states"][:, -1])
        else:
            assert torch.isfinite(hs[:, -1]).all()


@pytest.mark.parametrize("backend", ["cuda", "npu"])
@pytest.mark.parametrize("teacher", ["bf16", "fp8"])
def test_accelerator_host_and_resident_input_parity(backend, teacher):
    if backend == "npu" and not hasattr(torch, "npu"):
        pytest.importorskip("torch_npu")
    if not getattr(torch, backend).is_available():
        pytest.skip(f"{backend} device unavailable")
    codec, sample = _fixture(teacher)
    expected = codec.encode(sample)
    expected_output = codec.decode(expected)
    _assert_same_bytes(codec.encode(sample, device=backend), expected)
    assert codec.basis.device.type == "cpu"  # Single-use override is read only.
    codec.to(backend)
    assert codec.bits.device.type == "cpu"
    assert codec.basis.device.type == codec.levels.device.type == backend
    resident = {key: tensor.to(backend) for key, tensor in sample.items()}
    for tensors in (sample, resident):
        packed = codec.encode(tensors)
        _assert_same_bytes(packed, expected)
        _assert_same_bytes(codec.decode(packed), expected_output)
    resident["hidden_states"][0, 0, 0] = torch.inf
    with pytest.raises(ValueError, match="non-finite"):
        codec.encode(resident)
