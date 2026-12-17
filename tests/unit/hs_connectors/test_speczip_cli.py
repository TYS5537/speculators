"""Exercise the offline SpecZip workflow on a sparse, indexed BF16 cache."""

import json
import threading

import pytest
import torch
from hs_connectors.speczip import SpecZipCodec
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from scripts import speczip


def _write_sample(path, idx, size=128):
    sample = {
        "token_ids": torch.arange(idx, idx + size),
        "hidden_states": torch.randn(
            size, 3, 16, generator=torch.Generator().manual_seed(idx)
        ).bfloat16(),
    }
    save_file(sample, path / f"hs_{idx}.safetensors")


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "bf16"
    path.mkdir()
    _write_sample(path, 41)
    _write_sample(path, 3)
    return path


def _run(source, dest, *args):
    speczip.main(["--input-dir", str(source), "--output-dir", str(dest), *args])


def test_transcode_only_canonical_row_files(source, tmp_path):
    (source / "hs_11.safetensors").mkdir()
    (source / "hs_006.safetensors").touch()
    dest = tmp_path / "cache"
    _run(source, dest)
    assert {path.name for path in dest.glob("hs_*")} == {
        "hs_3.safetensors",
        "hs_41.safetensors",
    }


def test_convert_preserves_teacher_and_reports_actual_sizes(source, tmp_path, capsys):
    dest = tmp_path / "cache"
    original = {path.name: path.read_bytes() for path in source.iterdir()}
    _run(source, dest, "--ratio", "8", "--escape-fraction", "0")
    summary = json.loads(capsys.readouterr().out)
    codec = SpecZipCodec.load(dest / "speczip.safetensors")
    assert summary["tokens"] == 256
    assert summary["files"] == 2
    assert summary["escaped_tokens"] == 0
    assert summary["skipped"] == 0
    assert summary["target_ratio"] == 8
    assert summary["code_bytes_per_ordinary_token"] == 8
    assert summary["codec_id"] == bytes(codec.codec_id.tolist()).hex()
    assert summary["input_bytes"] == sum(map(len, original.values()))
    assert summary["output_bytes"] == sum(p.stat().st_size for p in dest.iterdir())
    assert summary["total_ratio"] == summary["input_bytes"] / summary["output_bytes"]
    assert summary["auxiliary_ratio"] == pytest.approx(8)
    assert summary["teacher_compression"] == "bf16"
    assert summary["teacher_bytes"] == 256 * 16 * 2
    assert summary["teacher_ratio"] == 1
    for name, contents in original.items():
        assert (source / name).read_bytes() == contents
        decoded = codec.decode(load_file(dest / name))
        sample = load_file(source / name)
        assert torch.equal(decoded["token_ids"], sample["token_ids"])
        hs = decoded["hidden_states"]
        assert hs.shape == sample["hidden_states"].shape
        assert torch.equal(hs[:, -1], sample["hidden_states"][:, -1])


def test_fp8_fit_only_and_resume_include_scale_bytes(source, tmp_path, capsys):
    dest = tmp_path / "fp8"
    _run(source, dest, "--fit-only", "--teacher-compression", "fp8")
    assert json.loads(capsys.readouterr().out)["teacher_compression"] == "fp8"
    _run(source, dest, "--resume")
    summary = json.loads(capsys.readouterr().out)
    assert summary["teacher_bytes"] == 256 * (16 + 4)
    assert summary["teacher_ratio"] == pytest.approx(32 / 20)
    packed = load_file(dest / "hs_3.safetensors")
    assert packed["speczip_teacher"].dtype == torch.float8_e4m3fn
    assert packed["speczip_teacher_scales"].shape == (128, 1)
    with pytest.raises(ValueError, match="teacher-compression"):
        _run(source, dest, "--resume", "--teacher-compression", "bf16")


def test_adaptive_teacher_transcode_and_resume(source, tmp_path, capsys):
    model = tmp_path / "target"
    model.mkdir()
    config = {
        "model_type": "qwen3",
        "vocab_size": 128,
        "hidden_size": 16,
        "rms_norm_eps": 1e-6,
    }
    (model / "config.json").write_text(json.dumps(config))
    save_file(
        {
            "model.norm.weight": torch.ones(16).bfloat16(),
            "lm_head.weight": torch.randn(128, 16).bfloat16(),
        },
        model / "model.safetensors",
    )
    dest = tmp_path / "topk"
    options = ["--teacher-compression", "topk", "--teacher-threshold", "0.99"]
    with pytest.raises(ValueError, match="teacher-model"):
        _run(source, dest, *options)
    _run(source, dest, *options, "--teacher-model", str(model))
    stats = json.loads(capsys.readouterr().out)
    assert stats["teacher_threshold"] == 0.99
    assert 1 <= stats["mean_k"] <= stats["max_k"] <= 128
    assert 0 <= stats["mean_tail_mass"] <= 0.01001
    assert stats["teacher_bytes"] == (
        (12 + 8 * stats["mean_k"]) * stats["tokens"] + 8 * stats["files"]
    )
    _run(source, dest, "--resume")
    assert json.loads(capsys.readouterr().out)["skipped"] == 2
    original = tmp_path / "auxiliary"
    _run(source, original, "--fit-only")
    capsys.readouterr()
    _run(
        source,
        dest,
        "--resume",
        "--codec",
        str(original / "speczip.safetensors"),
        "--teacher-compression",
        "topk",
    )
    assert json.loads(capsys.readouterr().out)["teacher_threshold"] == 0.99
    with pytest.raises(ValueError, match="teacher-threshold"):
        _run(source, dest, "--resume", "--teacher-threshold", "0.98")
    _write_sample(source, 8)
    _run(source, dest, "--resume", "--teacher-model", str(model))
    assert json.loads(capsys.readouterr().out)["files"] == 3


def test_reuse_codec_with_teacher_override(source, tmp_path, capsys):
    original, dest = tmp_path / "raw", tmp_path / "fp8"
    _run(source, original, "--fit-only")
    path = original / "speczip.safetensors"
    args = ["--codec", str(path), "--teacher-compression", "fp8"]
    _run(source, dest, *args)
    raw = SpecZipCodec.load(path)
    fp8 = SpecZipCodec.load(dest / "speczip.safetensors")
    assert raw.teacher_compression == "bf16"
    assert fp8.teacher_compression == "fp8"
    assert not torch.equal(raw.codec_id, fp8.codec_id)
    assert torch.equal(raw.basis, fp8.basis)
    capsys.readouterr()
    _run(source, dest, "--resume", *args)
    assert json.loads(capsys.readouterr().out)["skipped"] == 2
    with pytest.raises(ValueError, match="--codec does not match"):
        _run(source, dest, "--resume", "--codec", str(path))


def test_calibration_stream_restarts_and_caps_tokens(source):
    _write_sample(source, 9, 300)

    def batches():
        return list(speczip._calibration_batches(source, [9, 3, 41], 350))

    first = batches()
    assert [len(x) for x in first] == [256, 44, 50]
    assert torch.equal(torch.cat(first), torch.cat(batches()))
    expected = load_file(source / "hs_3.safetensors")["hidden_states"]
    assert torch.equal(first[-1], expected[:50])


@pytest.mark.parametrize(
    ("cap", "total", "escape", "solver"),
    [
        (155, 155, 0.01, "eigendecomposition"),
        (1000, 256, 0.0, "eigendecomposition"),
        (4, 4, 0.0, "SVD"),
    ],
)
def test_fit_progress_counts_real_tokens_and_preserves_codec(
    source, tmp_path, capsys, cap, total, escape, solver
):
    # The seeded shuffle keeps these two rows in order. Library calls stay quiet.
    reference = SpecZipCodec.fit(
        lambda: speczip._calibration_batches(source, [3, 41], cap),
        escape_fraction=escape,
    )
    assert not capsys.readouterr().err
    _run(
        source,
        tmp_path / "cache",
        "--fit-only",
        "--calibration-tokens",
        str(cap),
        "--escape-fraction",
        str(escape),
    )
    out, err = capsys.readouterr()
    assert json.loads(out)["codec_id"] == bytes(reference.codec_id.tolist()).hex()
    stages = ["PCA covariance"]
    if escape:
        stages += ["PCA outlier dimensions", "PCA outlier threshold"]
    else:
        assert "PCA outlier" not in err
    for stage in stages:
        assert any(
            stage in line and f"{total}/{total}" in line for line in err.splitlines()
        )
    assert f"PCA {solver}" in err
    assert "done [" in err
    assert "SpecZip bit allocation" in err
    assert "Saving SpecZip codebook" in err


def test_failed_decomposition_stops_progress_without_publishing(
    source, tmp_path, monkeypatch, capsys
):
    timers = []

    def fail(_matrix):
        timers.extend(t for t in threading.enumerate() if t.name == "speczip-fit-timer")
        raise RuntimeError("decomposition failed")

    monkeypatch.setattr(torch.linalg, "eigh", fail)
    dest = tmp_path / "cache"
    with pytest.raises(RuntimeError, match="decomposition failed"):
        _run(source, dest, "--fit-only")
    assert timers
    assert not any(t.is_alive() for t in timers)
    out, err = capsys.readouterr()
    assert not out
    assert "PCA eigendecomposition" in err
    assert "done" not in err
    assert not (dest / "speczip.safetensors").exists()


def test_fit_only_reuse_and_resume(source, tmp_path, capsys):
    dest = tmp_path / "train"
    codec = dest / "speczip.safetensors"
    _run(source, dest, "--fit-only", "--calibration-tokens", "155")
    assert list(dest.iterdir()) == [codec]
    original = codec.read_bytes()
    capsys.readouterr()
    _run(source, dest, "--resume")
    reuse = tmp_path / "eval"
    _run(source, reuse, "--codec", str(codec))
    assert "PCA" not in capsys.readouterr().err
    encoded = load_file(dest / "hs_3.safetensors")
    copy = load_file(reuse / "hs_3.safetensors")
    assert all(torch.equal(value, copy[key]) for key, value in encoded.items())
    _write_sample(source, 4)
    _run(source, dest, "--resume")
    assert codec.read_bytes() == original
    assert (dest / "hs_4.safetensors").is_file()
    assert json.loads(capsys.readouterr().out)["skipped"] == 2


def test_device_placement_only_once_and_only_for_new_rows(
    source, tmp_path, monkeypatch
):
    dest = tmp_path / "cache"
    placements = []
    original = SpecZipCodec.to

    def place(codec, device):
        placements.append(device)
        return original(codec, "cpu")

    monkeypatch.setattr(SpecZipCodec, "to", place)
    _run(source, dest, "--device", "cuda")
    assert placements == ["cuda"]
    _run(source, dest, "--resume", "--device", "cuda")
    assert placements == ["cuda"]


@pytest.mark.parametrize("key", ["token_ids", "hidden_states", "speczip_codes"])
def test_resume_rejects_changed_source_or_encoded_data(key, source, tmp_path):
    dest = tmp_path / "cache"
    _run(source, dest)
    path = (dest if key == "speczip_codes" else source) / "hs_41.safetensors"
    with safe_open(path, framework="pt") as f:
        metadata = f.metadata()
    tensors = {name: value.clone() for name, value in load_file(path).items()}
    tensors[key][0] += 1
    save_file(tensors, path, metadata=metadata)
    _write_sample(source, 0)
    with pytest.raises(ValueError, match="Stale or corrupt"):
        _run(source, dest, "--resume")
    assert not (dest / "hs_0.safetensors").exists()


def test_never_replace_an_existing_cache(source, tmp_path):
    with pytest.raises(SystemExit):
        _run(source, source)
    dest = tmp_path / "cache"
    _run(source, dest, "--fit-only", "--ratio", "4")
    with pytest.raises(FileExistsError, match="fresh output"):
        _run(source, dest)
    other = tmp_path / "other"
    _run(source, other, "--fit-only", "--ratio", "16")
    with pytest.raises(ValueError, match="does not match"):
        _run(source, dest, "--resume", "--codec", str(other / "speczip.safetensors"))
    with pytest.raises(SystemExit):
        _run(source, dest, "--resume", "--ratio", "8")


def test_partial_write_never_published(source, tmp_path, monkeypatch):
    dest = tmp_path / "cache"

    def fail(tensors, path, metadata):
        path.write_bytes(b"partial output")
        raise OSError("out of space")

    monkeypatch.setattr(speczip, "save_file", fail)
    with pytest.raises(OSError, match="out of space"):
        _run(source, dest)
    assert list(dest.iterdir()) == [dest / "speczip.safetensors"]


def test_rejects_non_bf16_cache(source, tmp_path):
    corrupt = {
        "hidden_states": torch.zeros(32, 3, 16),
        "token_ids": torch.arange(32),
    }
    save_file(corrupt, source / "hs_3.safetensors")
    with pytest.raises(ValueError, match="uncompressed BF16"):
        _run(source, tmp_path / "cache")
