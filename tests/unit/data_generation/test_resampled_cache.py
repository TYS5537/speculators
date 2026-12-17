"""Regeneration can resume without reordering HS, dropping a turn or changing masks."""

import json
from pathlib import Path

import pytest
import torch
from datasets import load_from_disk
from datasets.arrow_writer import ArrowWriter
from hs_connectors.speczip import SpecZipCodec
from hs_connectors.transfer import FileTransfer, SpecZipTransfer
from safetensors.torch import save_file

from speculators.data_generation.resampled_cache import ResampledCache
from speculators.train.data import ArrowDataset


def _open(root, codec=None):
    return ResampledCache(root, identity={"model": "toy"}, codec_path=codec)


def _sample(root, primary, turn, ids, mask, *, codec=None):
    row_id = f"{primary}-{turn}"
    path = root / ".work" / f"{row_id}.safetensors"
    payload = {
        "token_ids": torch.tensor(ids),
        "hidden_states": torch.arange(12 * len(ids)).view(-1, 3, 4).bfloat16(),
    }
    save_file(codec.encode(payload) if codec else payload, str(path))
    return {
        "id": row_id,
        "primary_id": primary,
        "metadata": {"turn": turn},
        "input_ids": ids,
        "loss_mask": mask,
        "hs_path": str(path),
    }


def test_resume_and_publish_in_source_order(tmp_path):
    root = tmp_path / "run"
    run = _open(root)
    assert run.codec is None
    last = _sample(root, "b", 0, [7, 3, 1], [0, 1, 1])
    run.commit(2, "b", [last])
    run = _open(root)
    assert run.contains(2, "b")
    assert not run.contains(0, "a")
    with pytest.raises(ValueError, match="changed"):
        run.contains(2, "another")
    with pytest.raises(FileExistsError):
        run.commit(2, "b", [last])
    first = _sample(root, "a", 0, [8, 1], [0, 1])
    second = _sample(root, "a", 1, [8, 1, 9, 4, 1], [0, 0, 0, 1, 0])
    run.commit(0, "a", [first, second])
    assert not (root / "ready.json").exists()
    assert run.finish() == _open(root).finish() == 3
    with pytest.raises(FileExistsError, match="finalized"):
        run.commit(3, "b", [last])
    assert json.loads((root / "ready.json").read_text()) == {
        "backend": "file",
        "rows": 3,
        "conversations": 2,
        "max_seq_len": 5,
        "replays": 0,
    }
    data = load_from_disk(str(root / "data"))
    train = ArrowDataset(
        64, root / "data", FileTransfer(root / "hidden_states"), on_missing="raise"
    )
    assert len(data) == 3
    for i, sample in enumerate([first, second, last]):
        row = data[i]
        assert row["id"] == sample["id"]
        assert row["primary_id"] == sample["primary_id"]
        assert row["input_ids"].tolist() == sample["input_ids"]
        assert row["loss_mask"].tolist() == sample["loss_mask"]
        assert row["seq_len"].item() == len(sample["input_ids"])
        cache = root / "hidden_states" / f"hs_{i}.safetensors"
        assert cache.samefile(sample["hs_path"])
        example = train[i]
        assert torch.equal(example["input_ids"], row["input_ids"])
        assert torch.equal(example["loss_mask"], row["loss_mask"])
        assert example["hidden_states"].size(0) == len(sample["input_ids"])
    frequency = torch.load(root / "data" / "token_freq.pt", weights_only=True)
    assert frequency == {1: 2, 3: 1, 4: 1}


def test_streams_rows_once_across_arrow_batches(tmp_path, monkeypatch):
    run = _open(tmp_path)
    samples = [_sample(tmp_path, "x", i, [0, i], [0, 1]) for i in range(129)]
    run.commit(0, "x", samples)
    written = []
    finalize = ArrowWriter.finalize

    def record_rows(writer, *args, **kwargs):
        result = finalize(writer, *args, **kwargs)
        written.append(result[0])
        return result

    monkeypatch.setattr(ArrowWriter, "finalize", record_rows)
    assert run.finish() == run.verify_ready() == sum(written) == len(samples)
    data = load_from_disk(str(tmp_path / "data"))
    assert data.format["type"] == "torch"
    assert data[:]["input_ids"].tolist() == [s["input_ids"] for s in samples]


def test_verify_ready_rejects_gaps_even_with_matching_file_count(tmp_path):
    run = _open(tmp_path)
    run.commit(0, "a", [_sample(tmp_path, "a", 0, [7, 1], [0, 1])])
    run.finish()
    cache = tmp_path / "hidden_states"
    (cache / "hs_0.safetensors").rename(cache / "hs_1.safetensors")
    with pytest.raises(ValueError, match="contiguous HS"):
        run.verify_ready()


def test_shorter_input_cannot_publish_stale_commits(tmp_path):
    run = _open(tmp_path)
    run.commit(0, "a", [_sample(tmp_path, "a", 0, [7, 1], [0, 1])])
    run.commit(1, "b", [_sample(tmp_path, "b", 0, [8, 2], [0, 1])])
    with pytest.raises(ValueError, match="Expected 1 conversations, found 2"):
        _open(tmp_path).finish(expected_conversations=1)
    assert not (tmp_path / "ready.json").exists()
    assert not (tmp_path / "data").exists()
    assert run.finish(expected_conversations=2) == 2
    with pytest.raises(ValueError, match="Expected 1 conversations, found 2"):
        _open(tmp_path).finish(expected_conversations=1)


def test_commit_is_all_or_nothing(tmp_path):
    run = _open(tmp_path)
    first = _sample(tmp_path, "a", 0, [7, 1], [0, 1])
    second = _sample(tmp_path, "a", 1, [7, 1, 2], [0, 0, 1])
    outside = tmp_path / "foreign.safetensors"
    outside.touch()
    for bad in (
        {"primary_id": "b"},
        {"loss_mask": [0, 1]},
        {"hs_path": str(outside)},
        {"hs_path": first["hs_path"]},
    ):
        with pytest.raises(ValueError):
            run.commit(0, "a", [first, {**second, **bad}])
        assert not run.contains(0, "a")
    run.commit(0, "a", [first, second])
    Path(second["hs_path"]).write_bytes(b"stale")
    with pytest.raises(ValueError, match="changed"):
        run.contains(0, "a")
    with pytest.raises(ValueError, match="changed"):
        run.finish()
    assert not (tmp_path / "ready.json").exists()


def test_resume_interrupted_publication(tmp_path, monkeypatch):
    run = _open(tmp_path)
    run.commit(0, "a", [_sample(tmp_path, "a", 0, [3, 2], [0, 1])])
    original = Path.rename

    def interrupt(path, target):
        if target == tmp_path / "hidden_states":
            raise OSError("simulated interruption")
        return original(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", interrupt)
        with pytest.raises(OSError, match="interruption"):
            run.finish()
    assert (tmp_path / "data").is_dir()
    assert not (tmp_path / "ready.json").exists()
    assert _open(tmp_path).finish() == 1
    assert (tmp_path / "hidden_states" / "hs_0.safetensors").is_file()
    assert (tmp_path / "ready.json").is_file()


def test_incompatible_or_foreign_output(tmp_path):
    (tmp_path / "data").mkdir()
    with pytest.raises(FileExistsError, match="empty"):
        _open(tmp_path)
    root = tmp_path / "new"
    run = _open(root)
    with pytest.raises(ValueError, match="identity"):
        ResampledCache(root, identity={"model": "other"}, codec_path=None)
    with pytest.raises(ValueError, match="No completed"):
        run.finish()
    (root / "data").mkdir()
    with pytest.raises(FileExistsError, match="Unexpected"):
        run.finish()
    assert not (root / "ready.json").exists()


def test_speczip_codebook_is_bound_to_run(tmp_path):
    codebook = tmp_path / "codebook.safetensors"
    batch = torch.randn(128, 3, 4).bfloat16()
    codec = SpecZipCodec.fit(lambda: [batch])
    codec.save(codebook)
    root = tmp_path / "new"
    run = _open(root, codebook)
    assert torch.equal(run.codec.codec_id, codec.codec_id)
    run.commit(0, "a", [_sample(root, "a", 0, [1, 3], [0, 1], codec=codec)])
    with pytest.raises(ValueError, match="codebook"):
        _open(root)
    assert _open(root, codebook).finish() == 1
    assert run.verify_ready() == 1
    published = SpecZipCodec.load(root / "hidden_states" / "speczip.safetensors")
    assert torch.equal(published.codec_id, codec.codec_id)
    assert json.loads((root / "ready.json").read_text())["backend"] == "speczip"
    train = ArrowDataset(
        64, root / "data", SpecZipTransfer(root / "hidden_states"), on_missing="raise"
    )
    example = train[0]
    assert example["input_ids"].tolist() == [1, 3]
    assert example["loss_mask"].tolist() == [0, 1]
    assert example["verifier_last_hidden_states"][-1].tolist() == [20, 21, 22, 23]
