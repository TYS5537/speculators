"""Numerical and format contracts of the joint auxiliary SpecZip codec."""

import pytest
import torch
from hs_connectors.speczip import SpecZipCodec
from hs_connectors.speczip_bits import CodeLayout, unpack_codes
from safetensors.torch import load_file, save_file


def _data(n=520):
    rng = torch.Generator().manual_seed(731)
    latent = torch.randn(n, 3, generator=rng)
    aux = latent @ torch.randn(3, 80, generator=rng) + 2
    teacher = torch.randn(n, 1, 16, generator=rng) * 100
    return torch.cat([aux.view(n, 5, 16), teacher], dim=1).bfloat16()


def _sample(hs):
    return {"hidden_states": hs, "token_ids": torch.arange(len(hs)) + 100}


def _fit(hs, **kwargs):
    return SpecZipCodec.fit(lambda: iter(hs.split(129)), **kwargs)


def test_held_out_pca_and_codebook_roundtrip(tmp_path):
    hs = _data(1088)
    codec = _fit(hs[:512], ratio=16, escape_fraction=0)
    path = tmp_path / "speczip.safetensors"
    codec.save(path)
    loaded = SpecZipCodec.load(path)
    assert torch.equal(loaded.codec_id, codec.codec_id)
    assert loaded.row_bytes == 10
    assert loaded.bits[:3].tolist() == [8, 8, 8]
    torch.testing.assert_close(loaded.mean, hs[:512, :-1].flatten(1).float().mean(0))
    sample = _sample(hs[512:])
    encoded = codec.encode(sample)
    assert encoded["speczip_codes"].shape == (576, 10)
    cache = tmp_path / "hs_1.safetensors"
    save_file(encoded, cache)
    result = loaded.decode(load_file(cache))
    assert torch.equal(sample["token_ids"], result["token_ids"])
    assert result["hidden_states"].dtype == torch.bfloat16
    output = result["hidden_states"]
    expected = sample["hidden_states"]
    assert torch.equal(
        output[:, -1].view(torch.int16), expected[:, -1].view(torch.int16)
    )
    err = (output[:, :-1].float() - expected[:, :-1].float()).square().mean()
    assert err / expected[:, :-1].float().var() < 0.01


def test_uniform_quantization_uses_bin_centers_and_saturates():
    # Sigma=1 for the only nonconstant component. Two bits give step 1.5.
    train = torch.zeros(16, 2, 1, dtype=torch.bfloat16)
    train[::2, 0] = 1
    train[1::2, 0] = -1
    codec = _fit(train, ratio=8, escape_fraction=0)
    assert codec.bits.tolist() == [2]
    assert codec.step.item() == 1.5
    test = train[:6].clone()
    test[:, 0, 0] = torch.tensor([-10, -2, -1, 1, 2, 10])
    packed = codec.encode(_sample(test))
    assert unpack_codes(packed["speczip_codes"], codec.bits).flatten().tolist() == [
        0,
        0,
        1,
        2,
        3,
        3,
    ]
    out = codec.decode(packed)["hidden_states"]
    assert out[:, 0, 0].tolist() == [-2.25, -2.25, -0.75, 0.75, 2.25, 2.25]
    packed["speczip_codes"][-1, -1] |= 128
    with pytest.raises(ValueError, match="padding"):
        codec.prepare_for_cache(packed, [100], allow_prefix=True)


def test_codec_reuses_layout_across_chunks_and_validates_teacher_tail(monkeypatch):
    hs = _data(513)
    codec = _fit(hs, teacher_compression="fp8")

    def unexpected_layout(*_args, **_kwargs):
        pytest.fail("bit layout must be built once per codebook")

    monkeypatch.setattr(CodeLayout, "__init__", unexpected_layout)
    packed = codec.encode(_sample(hs))
    prefix = codec.prepare_for_cache(packed, [100, 101], allow_prefix=True)
    decoded = codec.decode(packed)["hidden_states"]
    assert torch.equal(codec.decode(prefix)["hidden_states"], decoded[:2])

    # This product is finite in FP32 but overflows BF16 after scaling. The
    # last chunk must be checked even when saving only a short prefix.
    packed["speczip_teacher"][-1].zero_()
    packed["speczip_teacher"][-1, 0] = 1.0
    packed["speczip_teacher_scales"][-1] = torch.finfo(torch.float32).max
    with pytest.raises(ValueError, match="Non-finite"):
        codec.prepare_for_cache(packed, [100], allow_prefix=True)
    with pytest.raises(ValueError, match="Non-finite"):
        codec.decode(packed)


@pytest.mark.parametrize("teacher", ["bf16", "fp8"])
def test_packed_prefix_preserves_mixed_rows_and_checks_suffix(teacher):
    hs = _data(512)
    hs[[1, 4], 0, 0] = 5000
    codec = _fit(hs, ratio=8, escape_fraction=2 / 512, teacher_compression=teacher)
    packed = codec.encode(_sample(hs[:6]))
    assert packed["speczip_indices"].tolist() == [1, 4]
    full = codec.decode(packed)["hidden_states"]
    tokens = packed["token_ids"].tolist()
    assert codec.prepare_for_cache(packed, tokens) is packed
    for n in [1, 2, 4, 5]:
        prefix = codec.prepare_for_cache(packed, tokens[:n], allow_prefix=True)
        assert torch.equal(codec.decode(prefix)["hidden_states"], full[:n])

    with pytest.raises(ValueError, match="token IDs"):
        codec.prepare_for_cache(packed, tokens[:3])
    packed["speczip_rows"][-1, 0] = torch.nan
    with pytest.raises(ValueError, match="escape rows"):
        codec.prepare_for_cache(packed, tokens[:3], allow_prefix=True)
    packed["speczip_rows"][-1, 0] = 0.0
    packed["speczip_teacher"][-1, 0] = torch.nan
    with pytest.raises(ValueError, match="teacher"):
        codec.prepare_for_cache(packed, tokens[:3], allow_prefix=True)


def test_escape_mixed_and_all_rows():
    hs = _data(1024)
    hs[[0, 256, 511, 1023], 3, 4] = 5000
    hs[5, -1, 3] = 20000
    codec = _fit(hs, ratio=8, escape_fraction=4 / 1024)
    sample = _sample(hs)
    packed = codec.encode(sample)
    ids = packed["speczip_indices"]
    assert ids.tolist() == [0, 256, 511, 1023]
    assert len(packed["speczip_codes"]) == 1020
    size = sum(
        packed[k].nbytes for k in ("speczip_codes", "speczip_indices", "speczip_rows")
    )
    assert size <= hs[:, :-1].nbytes / 8
    restored = codec.decode(packed)["hidden_states"]
    assert torch.equal(restored[ids], hs[ids])
    assert torch.equal(restored[:, -1], hs[:, -1])
    for subset in (hs[ids], hs[:0]):
        exact = codec.encode(_sample(subset))
        assert len(exact["speczip_codes"]) == 0
        assert torch.equal(codec.decode(exact)["hidden_states"], subset)


@pytest.mark.parametrize("teacher", ["bf16", "fp8"])
def test_prefix_decode_only_projects_required_blocks(teacher, monkeypatch):
    hs = _data(1024)
    hs[[0, 256, 511, 1023], 3, 4] = 5000
    codec = _fit(hs, ratio=8, escape_fraction=4 / 1024, teacher_compression=teacher)
    packed = codec.encode(_sample(hs))
    assert packed["speczip_indices"].tolist() == [0, 256, 511, 1023]
    reference = codec.decode(packed)
    blocks = []
    addmm = torch.addmm

    def record(mean, coeffs, basis):
        blocks.append(len(coeffs))
        return addmm(mean, coeffs, basis)

    monkeypatch.setattr(torch, "addmm", record)
    for n in (0, 1, 2, 256, 257, 258, 259, 511, 512, 800, 1024, 2048):
        blocks.clear()
        actual = codec.decode(packed, max_tokens=n)
        for key, tensor in reference.items():
            assert torch.equal(actual[key], tensor[:n])
        ordinary = min(n, len(hs)) - int((packed["speczip_indices"] < n).sum())
        assert blocks == [256, 256, 256, 252][: (ordinary + 255) // 256]

    packed["speczip_rows"][-1, 0] = torch.nan
    with pytest.raises(ValueError, match="escape rows"):
        codec.decode(packed, max_tokens=2)
    packed["speczip_rows"][-1, 0] = 0
    packed["speczip_teacher"][-1, 0] = torch.nan
    with pytest.raises(ValueError, match="teacher"):
        codec.decode(packed, max_tokens=2)


@pytest.mark.parametrize("limit", [-1, 1.5, True])
def test_invalid_decode_limit(limit):
    codec = _fit(_data())
    with pytest.raises(ValueError, match="max_tokens"):
        codec.decode({}, max_tokens=limit)


def test_constant_calibration_no_retained_components(tmp_path):
    hs = torch.ones(64, 3, 4, dtype=torch.bfloat16)
    codec = _fit(hs)
    assert codec.row_bytes == 0
    sample = _sample(hs)
    packed = codec.encode(sample)
    path = tmp_path / "zero.safetensors"
    codec.save(path)
    assert torch.equal(SpecZipCodec.load(path).decode(packed)["hidden_states"], hs)
    assert torch.equal(codec.decode(packed, max_tokens=2)["hidden_states"], hs[:2])


def test_short_calibration_with_five_qwen_width_taps():
    # Exercise the thin decomposition on a real tap layout without allocating
    # a full 12,800 x 12,800 matrix for a smoke test.
    rng = torch.Generator().manual_seed(31)
    hs = torch.randn(32, 6, 2560, dtype=torch.bfloat16, generator=rng)
    codec = _fit(hs, escape_fraction=0)
    assert codec.mean.numel() == 12800
    assert codec.bits.numel() == len(hs) - 1
    packed = codec.encode(_sample(hs))
    restored = codec.decode(packed)["hidden_states"]
    assert restored.shape == hs.shape
    assert torch.equal(restored[:, -1], hs[:, -1])
    assert (restored.float() - hs.float()).square().mean() < 0.01


def test_teacher_is_independent_of_pca_and_escape():
    hs = _data()
    other = hs.clone()
    other[:, -1] *= 2048
    original = _fit(hs)
    changed = _fit(other)
    assert torch.equal(original.codec_id, changed.codec_id)
    a = original.encode(_sample(hs))
    b = original.encode(_sample(other))
    assert torch.equal(a["speczip_codes"], b["speczip_codes"])
    assert not torch.equal(a["speczip_teacher"], b["speczip_teacher"])


def test_legacy_teacher_codebook_keeps_original_fingerprint():
    # Fixture encoded by commit 65a9681, before the teacher option was added.
    codec = SpecZipCodec(
        (2, 2),
        torch.tensor([2.0, 3.0]),
        torch.eye(2),
        torch.tensor([5, 3]),
        torch.tensor([0.5, 1.0]),
        torch.empty(0, dtype=torch.int64),
        0.0,
        4.0,
    )
    assert bytes(codec.codec_id.tolist()).hex() == (
        "a00251a588681d6b2d10470d2d32ae349f18bfacf73912d31665a27f4c5ecac5"
    )


def test_fp8_teacher_only_changes_supervision(tmp_path):
    hs = _data(1024)
    hs[5, 2, 3] = 8192
    hs[0, -1] = 0
    hs[1, -1] = torch.finfo(torch.bfloat16).max
    bf16 = _fit(hs)
    fp8 = _fit(hs, teacher_compression="fp8")
    assert not torch.equal(fp8.codec_id, bf16.codec_id)
    raw = _sample(hs)
    original = bf16.encode(raw)
    packed = fp8.encode(raw)
    assert packed["speczip_indices"].tolist() == [5]
    for key in ("token_ids", "speczip_codes", "speczip_rows", "speczip_indices"):
        assert torch.equal(original[key], packed[key])
    for codec, wrong in ((bf16, packed), (fp8, original)):
        with pytest.raises(ValueError, match="codebook ID"):
            codec.decode(wrong)
    fp8.save(tmp_path / "speczip.safetensors")
    save_file(packed, tmp_path / "hs_0.safetensors")
    reader = SpecZipCodec.load(tmp_path / "speczip.safetensors")
    assert reader.teacher_compression == "fp8"
    out = reader.decode(load_file(tmp_path / "hs_0.safetensors"))["hidden_states"]
    assert torch.equal(out[:, :-1], bf16.decode(original)["hidden_states"][:, :-1])
    assert torch.equal(out[:2, -1], hs[:2, -1])
    teacher = hs[2:, -1].float()
    error = (out[2:, -1].float() - teacher).square().mean()
    assert 0 < error / teacher.square().mean() < 0.002
    for part in (hs[:0], hs[:1], hs[5:6]):
        assert (
            reader.decode(reader.encode(_sample(part)))["hidden_states"].shape
            == part.shape
        )


def test_teacher_mode_and_scale_validation():
    hs = _data(32)
    with pytest.raises(ValueError, match="teacher_compression"):
        _fit(hs, teacher_compression="unknown")
    codec = _fit(hs, teacher_compression="fp8")
    packed = codec.encode(_sample(hs))
    scales = packed.pop("speczip_teacher_scales")
    with pytest.raises(ValueError, match="teacher scales"):
        codec.decode(packed)
    for invalid in (
        scales.unsqueeze(-1),
        scales.bfloat16(),
        scales * 0,
        -scales,
        scales * torch.nan,
        scales * torch.inf,
    ):
        with pytest.raises(ValueError, match="teacher scales"):
            codec.decode({**packed, "speczip_teacher_scales": invalid})
    packed["speczip_teacher_scales"] = scales
    with pytest.raises(ValueError, match="speczip_teacher"):
        codec.decode({**packed, "speczip_teacher": hs[:, -1]})
    packed["speczip_teacher"][0, 0] = torch.nan
    with pytest.raises(ValueError, match="Non-finite"):
        codec.decode(packed)
    original = _fit(hs)
    with pytest.raises(ValueError, match="Unexpected teacher scales"):
        original.decode(
            {**original.encode(_sample(hs)), "speczip_teacher_scales": scales}
        )


@pytest.mark.parametrize("ratio", [0, 1, float("nan"), float("inf"), 2000])
def test_invalid_budget(ratio):
    with pytest.raises(ValueError, match="ratio"):
        _fit(_data(), ratio=ratio)


def test_bad_input_rejected():
    hs = _data()
    codec = _fit(hs)
    for wrong in (hs[:, :-1], hs.float(), hs[:, 0], hs[:, :1]):
        with pytest.raises(ValueError, match="BF16"):
            codec.encode(_sample(wrong))
    with pytest.raises(ValueError, match="different lengths"):
        codec.encode({**_sample(hs), "token_ids": torch.arange(8)})
    with pytest.raises(ValueError, match="nonempty"):
        _fit(hs[:0])
    with pytest.raises(ValueError, match="at least two"):
        _fit(hs[:1])
    with pytest.raises(ValueError, match="escape_fraction"):
        _fit(hs, escape_fraction=1)
    hs[-1, -1, 1] = torch.nan
    with pytest.raises(ValueError, match="non-finite"):
        codec.encode(_sample(hs))
    with pytest.raises(ValueError, match="Non-finite"):
        _fit(hs)


def test_invalid_packed_caches_and_codec_rejected(tmp_path):
    hs = _data()
    codec = _fit(hs)
    packed = codec.encode(_sample(hs))
    wrong = _fit(hs, ratio=8)
    with pytest.raises(ValueError, match="codebook"):
        wrong.decode(packed)
    for key, value in (
        ("speczip_codes", packed["speczip_codes"][:, :-1]),
        ("speczip_indices", torch.tensor([1, 1])),
        ("speczip_indices", torch.tensor([-1])),
        ("speczip_teacher", hs[:, -1].float()),
        ("speczip_rows", hs[:, 1]),
        ("hidden_states", hs),
    ):
        with pytest.raises(ValueError):
            codec.decode({**packed, key: value})
    path = tmp_path / "bad.safetensors"
    codec.save(path)
    bad = {k: v.clone() for k, v in load_file(path).items()}
    bad["basis"][0, 0] += 0.1
    save_file(bad, path)
    with pytest.raises(ValueError, match="fingerprint"):
        SpecZipCodec.load(path)
