"""Sparse teacher serialization, validation and isolation from auxiliary PCA."""

from dataclasses import replace

import pytest
import torch
from hs_connectors.speczip import SpecZipCodec
from safetensors.torch import load_file, save_file


def _project(teacher, threshold):
    # An identity output head makes the expected row alignment explicit.
    probs, ids = teacher.float().softmax(-1).sort(descending=True, stable=True)
    keep = (probs.cumsum(-1) - probs) < threshold
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), keep.sum(-1).cumsum(0)])
    return {
        "speczip_teacher_offsets": offsets,
        "speczip_teacher_ids": ids[keep].int(),
        "speczip_teacher_probs": probs[keep],
        "speczip_teacher_tail": (probs * ~keep).sum(-1),
    }


@pytest.fixture
def example():
    rng = torch.Generator().manual_seed(1)
    hs = torch.randn(128, 3, 4, generator=rng).bfloat16()
    codec = SpecZipCodec.fit(
        lambda: [hs], teacher_compression="topk", teacher_vocab_size=4
    )
    hs = hs[:4].clone()
    hs[1, 0, 1] = 1000  # Exercise prefix trimming across an escaped auxiliary row.
    hs[:, -1] = torch.tensor([[0, 0, 0, 10], [8, 8, 0, 0], [0] * 4, [0, 6, 6, 6]])
    return codec, {"token_ids": torch.arange(4), "hidden_states": hs}


def test_topk_roundtrip_and_ragged_prefix(example, tmp_path, monkeypatch):
    # The third token needs a whole batch even when it exceeds this budget.
    monkeypatch.setattr("hs_connectors.speczip._VALIDATION_ENTRIES", 3)
    codec, sample = example
    packed = codec.encode(sample, teacher_projector=_project)
    assert "speczip_teacher" not in packed
    assert packed["speczip_teacher_offsets"].tolist() == [0, 1, 3, 7, 10]
    assert packed["speczip_indices"].tolist() == [1]
    path = tmp_path / "speczip.safetensors"
    codec.save(path)
    restored = SpecZipCodec.load(path)
    assert restored.teacher_threshold == 0.999
    assert restored.teacher_vocab_size == 4
    assert torch.equal(restored.codec_id, codec.codec_id)
    save_file(packed, tmp_path / "hs_0.safetensors")
    packed = load_file(tmp_path / "hs_0.safetensors")
    tokens = sample["token_ids"].tolist()
    assert restored.prepare_for_cache(packed, tokens) is packed
    dense = replace(codec, teacher_compression="bf16")
    aux = dense.decode(dense.encode(sample))["hidden_states"][:, :-1]
    for n in range(len(tokens) + 1):
        prefix = restored.prepare_for_cache(packed, tokens[:n], allow_prefix=True)
        result = restored.decode(prefix)
        limited = restored.decode(packed, max_tokens=n)
        for key, tensor in result.items():
            assert torch.equal(limited[key], tensor)
        assert torch.equal(result["hidden_states"], aux[:n])
        assert result["token_ids"].tolist() == tokens[:n]
        vocab = result["speczip_teacher_vocab_size"]
        assert vocab.shape == ()
        assert vocab.dtype == torch.int64
        assert vocab.item() == 4
        expected = _project(sample["hidden_states"][:n, -1], codec.teacher_threshold)
        for key, tensor in expected.items():
            assert torch.equal(result[key], tensor)


def test_teacher_options_and_fingerprint(example, tmp_path):
    codec, sample = example
    for option in (0, -1, 1.01, float("nan")):
        with pytest.raises(ValueError, match="teacher_threshold"):
            replace(codec, teacher_threshold=option)
    for option in (0, -1, 4.5, 2**31):
        with pytest.raises(ValueError, match="teacher_vocab_size"):
            replace(codec, teacher_vocab_size=option)
    packed = codec.encode(sample, teacher_projector=_project)
    for wrong in (
        replace(codec, teacher_threshold=0.9),
        replace(codec, teacher_vocab_size=8),
        replace(codec, teacher_compression="bf16"),
        replace(codec, teacher_compression="fp8"),
    ):
        with pytest.raises(ValueError, match="codebook ID"):
            wrong.decode(packed)
    path = tmp_path / "speczip.safetensors"
    codec.save(path)
    data = load_file(path)
    data["teacher_threshold"] *= 0.99
    save_file(data, tmp_path / "corrupt.safetensors")
    with pytest.raises(ValueError, match="fingerprint"):
        SpecZipCodec.load(tmp_path / "corrupt.safetensors")


def test_topk_requires_matching_projection(example):
    codec, sample = example
    with pytest.raises(ValueError, match="teacher_projector"):
        codec.encode(sample)

    class WrongHead:
        vocab_size = 16

    with pytest.raises(ValueError, match="dimensions"):
        codec.encode(sample, teacher_projector=WrongHead())


def test_topk_rejects_malformed_rows_even_when_trimming_suffix(example):
    codec, sample = example
    packed = codec.encode(sample, teacher_projector=_project)
    for key, bad in (
        ("offsets", torch.tensor([0, 1, 3, 3, 10])),
        ("offsets", torch.tensor([0, 1, 3, 7, 9])),
        ("ids", packed["speczip_teacher_ids"].long()),
        ("probs", packed["speczip_teacher_probs"].half()),
        ("tail", packed["speczip_teacher_tail"][:-1]),
        ("scales", torch.ones(4, 1)),
    ):
        with pytest.raises(ValueError, match="teacher"):
            codec.decode({**packed, "speczip_teacher_" + key: bad})

    for key, index, value in (
        ("ids", -1, 4),
        ("ids", -1, -1),
        ("ids", -1, 1),  # duplicate within the final token
        ("probs", -1, 0.4),
        ("probs", -1, torch.nan),
        ("tail", -1, torch.inf),
        ("tail", -1, -0.25),
        ("tail", -1, 0.1),
    ):
        field = "speczip_teacher_" + key
        bad = packed[field].clone()
        bad[index] = value
        with pytest.raises(ValueError, match="teacher"):
            codec.prepare_for_cache({**packed, field: bad}, [0], allow_prefix=True)
        with pytest.raises(ValueError, match="teacher"):
            codec.decode({**packed, field: bad}, max_tokens=1)

    # Normalization alone cannot establish the configured coverage.
    packed["speczip_teacher_probs"][-1] -= 0.1
    packed["speczip_teacher_tail"][-1] += 0.1
    with pytest.raises(ValueError, match="coverage"):
        codec.decode(packed)
