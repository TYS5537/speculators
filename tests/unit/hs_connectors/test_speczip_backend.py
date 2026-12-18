"""SpecZip cache reads, trainer-side generation and publication contracts."""

import argparse
import pickle
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
from datasets import Dataset
from hs_connectors.speczip import SpecZipCodec
from safetensors.torch import load_file, save_file

from hs_connectors import (
    FileBackend,
    HiddenStatesBackend,
    SpecZipBackend,
    SpecZipTransfer,
)
from speculators.models.eagle3.data import shift_batch
from speculators.train import data as data_module
from speculators.train.config.schema import TrainConfig
from speculators.train.dataloader import create_train_val_loaders
from speculators.train.legacy_cli import parse_train_args
from speculators.train.noise_transforms import AddGaussianNoise, AddUniformNoise


@pytest.fixture(params=["bf16", "fp8"])
def teacher_compression(request):
    return request.param


@pytest.fixture
def sample(tmp_path, teacher_compression):
    data = torch.randn(96, 3, 8, generator=torch.Generator().manual_seed(42))
    data = data.bfloat16()
    codec = SpecZipCodec.fit(
        lambda: [data],
        ratio=8,
        escape_fraction=0.0,
        teacher_compression=teacher_compression,
    )
    codec.save(tmp_path / "speczip.safetensors")
    return {"hidden_states": data[:8], "token_ids": torch.arange(8)}


@pytest.mark.parametrize("drafter", ["leagle", "dspark"])
def test_backend_discovery_and_training_clis(drafter, tmp_path):
    assert HiddenStatesBackend.registry["speczip"] is SpecZipBackend
    flags = [
        "--speculator-type",
        drafter,
        "--verifier-name-or-path",
        "target",
        "--hidden-states-backend",
        "speczip",
        "--hidden-states-path",
        str(tmp_path),
    ]
    typed = argparse.Namespace(**TrainConfig.resolve(flags).flatten())
    for args in (typed, parse_train_args(flags)):
        assert args.hidden_states_backend == "speczip"
        transfer = SpecZipBackend.from_train_args(args, "other")
        assert isinstance(transfer, SpecZipTransfer)
        assert transfer.hidden_states_path == tmp_path

    # vLLM produces BF16 files. The training backend owns the codebook.
    assert SpecZipBackend.build_kv_transfer_config(typed) == (
        FileBackend.build_kv_transfer_config(typed)
    )
    typed.hidden_states_path = None
    default = SpecZipBackend.from_train_args(typed, str(tmp_path))
    assert default.hidden_states_path == tmp_path / "hidden_states"
    typed.legacy_data = True
    with pytest.raises(ValueError, match="Arrow"):
        SpecZipBackend.from_train_args(typed, str(tmp_path))


def test_missing_codec_and_generated_file_fail_loudly(tmp_path):
    transfer = SpecZipTransfer(tmp_path)
    with pytest.raises(FileNotFoundError, match="speczip.safetensors"):
        transfer.get_cached(0)
    with pytest.raises(FileNotFoundError, match="req-1"):
        transfer.get_generated(str(tmp_path / "req-1.safetensors"))


def test_cached_rows_require_the_calibrated_format_and_fingerprint(tmp_path, sample):
    transfer = SpecZipTransfer(tmp_path)
    assert transfer.get_cached(99) is None
    save_file(sample, tmp_path / "hs_0.safetensors")
    with pytest.raises(ValueError, match="SpecZip"):
        transfer.get_cached(0)
    different = SpecZipCodec.fit(lambda: [sample["hidden_states"]], ratio=16)
    save_file(different.encode(sample), tmp_path / "hs_1.safetensors")
    with pytest.raises(ValueError, match="SpecZip"):
        transfer.get_cached(1)


def test_worker_loads_codec_once_and_does_not_pass_on_generated_handles(
    tmp_path, sample
):
    handle = str(tmp_path / "request.safetensors")
    save_file(sample, handle)
    with patch.object(SpecZipCodec, "load", wraps=SpecZipCodec.load) as load:
        transfer = SpecZipTransfer(tmp_path)
        load.assert_not_called()
        transfer.get_generated(handle)
        transfer.get_cached(0)
        load.assert_called_once()
        worker = pickle.loads(pickle.dumps(transfer))  # noqa: S301
        with pytest.raises(ValueError, match="get_generated"):
            worker.cache(handle, 0)
        transfer.cache(handle, 0)
        assert worker.get_cached(0) is not None
        assert load.call_count == 2


def _online_dataset(tmp_path, sample, monkeypatch, on_generate="cache"):
    # Keep the real Arrow formatting and the trainer's alignment checks, mock
    # only the vLLM request returning the path to a BF16 file.
    dataset = Dataset.from_dict(
        {
            "input_ids": [list(range(8))],
            "loss_mask": [[0, 0, 1, 1, 1, 1, 1, 1]],
            "seq_len": [8],
        }
    ).with_format("torch")
    monkeypatch.setattr(data_module, "load_from_disk", lambda _: dataset)
    handle = tmp_path / "request.safetensors"
    save_file(sample, handle)
    monkeypatch.setattr(
        data_module, "generate_hidden_states", lambda *a, **kw: str(handle)
    )
    training = data_module.ArrowDataset(
        max_len=8,
        datapath=tmp_path,
        transfer=SpecZipTransfer(tmp_path),
        on_generate=on_generate,
    )
    training.client = Mock()
    return training, handle


def _cached_loaders(tmp_path, sample, monkeypatch, preprocess):
    codec = SpecZipCodec.load(tmp_path / "speczip.safetensors")
    packed = codec.encode(sample)
    for i in range(3):
        save_file(packed, tmp_path / f"hs_{i}.safetensors")
    dataset = Dataset.from_dict(
        {
            "input_ids": [list(range(8))] * 3,
            "loss_mask": [[0, 0, 1, 0, 1, 1, 1, 1]] * 3,
            "seq_len": [8] * 3,
        }
    )
    monkeypatch.setattr(data_module, "load_from_disk", lambda _: dataset)
    return create_train_val_loaders(
        data_path=str(tmp_path),
        total_seq_len=5,
        hidden_states_dtype=torch.bfloat16,
        noise_std=0.05,
        transfer=SpecZipTransfer(tmp_path),
        vllm_endpoint="unused",
        on_missing="raise",
        on_generate="cache",
        verifier_name_or_path="unused",
        request_timeout=10,
        max_retries=0,
        hidden_size=8,
        num_target_layers=2,
        num_workers=0,
        prefetch_factor=1,
        preprocess=preprocess,
        train_data_ratio=2 / 3,
    )


@pytest.mark.parametrize(("preprocess", "needed"), [(None, 5), (shift_batch, 6)])
def test_prefix_training_matches_full_decode_and_rng(
    tmp_path, sample, monkeypatch, preprocess, needed
):
    loaders = _cached_loaders(tmp_path, sample, monkeypatch, preprocess)
    path = tmp_path / "hs_0.safetensors"
    original = path.read_bytes()
    for loader in loaders:
        dataset = loader.dataset
        assert dataset.approx_lengths == [8] * len(dataset)
        assert dataset.cache_max_tokens == needed
        state = torch.get_rng_state()
        rows = [dataset[i] for i in range(len(dataset))]
        assert all(len(row["input_ids"]) == needed for row in rows)
        actual = [loader.collate_fn([row]) for row in rows]
        after = torch.get_rng_state()

        torch.set_rng_state(state)
        dataset.cache_max_tokens = None
        for index, batch in enumerate(actual):
            expected = loader.collate_fn([dataset[index]])
            assert batch.keys() == expected.keys()
            for key, value in expected.items():
                torch.testing.assert_close(batch[key], value, rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), after)
    assert path.read_bytes() == original
    assert torch.equal(loaders[0].dataset[0]["input_ids"], sample["token_ids"])


@pytest.mark.parametrize(
    "transform",
    [
        AddGaussianNoise(),
        AddUniformNoise(tensors=("hidden_states", "verifier_last_hidden_states")),
    ],
)
def test_prefix_falls_back_for_other_transforms(
    tmp_path, sample, monkeypatch, transform
):
    train, _ = _cached_loaders(tmp_path, sample, monkeypatch, None)
    dataset = train.dataset
    dataset.transform = transform
    state = torch.get_rng_state()
    actual = dataset[0]
    assert "_noise_tail_rows" not in actual
    after = torch.get_rng_state()
    torch.set_rng_state(state)
    dataset.cache_max_tokens = None
    expected = dataset[0]
    assert torch.equal(after, torch.get_rng_state())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    train.collate_fn([actual])


def test_prefix_miss_with_null_messages(tmp_path, sample, monkeypatch):
    dataset, _ = _online_dataset(tmp_path, sample, monkeypatch)
    dataset.data = dataset.data.add_column("messages", [None])
    dataset.cache_max_tokens = 3
    dataset.on_missing = "skip"
    assert dataset[0] is None
    dataset.on_missing = "warn"
    with pytest.warns(UserWarning, match="Skipping"):
        assert dataset[0] is None


def test_prefix_cache_keeps_full_token_validation(tmp_path, sample, monkeypatch):
    sample["token_ids"][-1] += 1
    train, _ = _cached_loaders(tmp_path, sample, monkeypatch, None)
    with pytest.raises(ValueError, match="token IDs.*row 0"):
        train.dataset[0]
    transfer = train.dataset.transfer
    ids = sample["token_ids"][:-1]
    with pytest.raises(ValueError, match="token IDs"):
        transfer.get_cached_prefix(0, ids, max_tokens=3)
    with pytest.raises(ValueError, match="token IDs"):
        transfer.get_cached_prefix(0, ids + 1, max_tokens=3, allow_prefix=True)
    row = transfer.get_cached_prefix(0, ids, max_tokens=3, allow_prefix=True)
    assert torch.equal(row["token_ids"], ids[:3])


def test_prefix_cache_miss_still_generates_and_saves_whole_row(
    tmp_path, sample, monkeypatch
):
    dataset, handle = _online_dataset(tmp_path, sample, monkeypatch)
    dataset.cache_max_tokens = 3
    assert len(dataset[0]["input_ids"]) == 8
    assert not handle.exists()
    assert len(dataset[0]["input_ids"]) == 3
    assert torch.equal(dataset.transfer.get_cached(0)["token_ids"], sample["token_ids"])


@pytest.mark.parametrize("action", ["cache", "delete"])
def test_arrow_generation_uses_decoded_hs_from_the_first_step(
    tmp_path, sample, monkeypatch, action, teacher_compression
):
    dataset, handle = _online_dataset(tmp_path, sample, monkeypatch, action)
    first = dataset[0]
    assert not handle.exists()
    assert not dataset.transfer._pending
    assert torch.equal(first["input_ids"], sample["token_ids"])
    teacher = sample["hidden_states"][:, -1]
    if teacher_compression == "fp8":
        fp8_max = torch.finfo(torch.float8_e4m3fn).max
        scales = teacher.float().abs().amax(dim=1, keepdim=True) / fp8_max
        quantized = (teacher.float() / scales).to(torch.float8_e4m3fn)
        restored = (quantized.float() * scales).bfloat16()
        assert not torch.equal(restored, teacher)
    else:
        restored = teacher
    assert first["verifier_last_hidden_states"].dtype == torch.bfloat16
    assert torch.equal(first["verifier_last_hidden_states"], restored)
    assert first["loss_mask"].tolist() == [0, 0, 1, 1, 1, 1, 1, 1]
    assert first["hidden_states"].shape == (8, 16)
    assert not torch.equal(
        first["hidden_states"], sample["hidden_states"][:, :-1].flatten(1)
    )

    cached = tmp_path / "hs_0.safetensors"
    if action == "delete":
        assert not cached.exists()
    else:
        packed = load_file(cached)
        assert "speczip_codes" in packed
        assert "hidden_states" not in packed
        if teacher_compression == "fp8":
            assert packed["speczip_teacher"].dtype == torch.float8_e4m3fn
            assert packed["speczip_teacher_scales"].dtype == torch.float32
            assert torch.equal(packed["speczip_teacher_scales"], scales)
            assert torch.equal(packed["speczip_teacher"].float(), quantized.float())
        else:
            assert "speczip_teacher_scales" not in packed
            assert packed["speczip_teacher"].dtype == torch.bfloat16
        dataset.on_missing = "raise"
        second = dataset[0]
        for key, tensor in first.items():
            assert torch.equal(second[key], tensor)


def test_invalid_generated_tokens_never_enter_the_cache(tmp_path, sample, monkeypatch):
    sample["token_ids"] += 1
    dataset, _ = _online_dataset(tmp_path, sample, monkeypatch)
    with pytest.raises(ValueError, match="Token ids"):
        dataset[0]
    assert not dataset.transfer._pending
    assert not (tmp_path / "hs_0.safetensors").exists()


@pytest.mark.parametrize("action", ["cache", "delete"])
def test_producer_packed_hs_skip_trainer_encoding(
    tmp_path, sample, monkeypatch, action
):
    dataset, handle = _online_dataset(tmp_path, sample, monkeypatch, action)
    codec = SpecZipCodec.load(tmp_path / "speczip.safetensors")
    packed = codec.encode(sample)
    expected = codec.decode(packed)["hidden_states"]
    lock = Path(str(handle) + ".lock")
    lock.touch()
    original = tmp_path / "original.safetensors"

    def finish_write(path, timeout):
        assert Path(path) == lock
        assert timeout == 300
        save_file(packed, handle, metadata={"producer": "vllm"})
        original.hardlink_to(handle)
        lock.unlink()

    monkeypatch.setattr("hs_connectors.transfer.wait_for_lock", finish_write)
    with (
        patch.object(SpecZipCodec, "encode", side_effect=AssertionError),
        patch("hs_connectors.cache_io.save_file", side_effect=AssertionError),
    ):
        row = dataset[0]
    assert not handle.exists()
    assert not dataset.transfer._pending
    assert torch.equal(row["hidden_states"], expected[:, :-1].flatten(1))
    assert torch.equal(row["verifier_last_hidden_states"], expected[:, -1])
    cached = tmp_path / "hs_0.safetensors"
    if action == "cache":
        assert cached.samefile(original)
        published = load_file(cached)
        assert published.keys() == packed.keys()
        for name, tensor in packed.items():
            assert published[name].dtype == tensor.dtype
            assert torch.equal(published[name], tensor)
    else:
        assert not cached.exists()


def test_mismatched_producer_codebook_preserves_source(tmp_path, sample, monkeypatch):
    dataset, handle = _online_dataset(tmp_path, sample, monkeypatch)
    codec = SpecZipCodec.load(tmp_path / "speczip.safetensors")
    packed = codec.encode(sample)
    packed["speczip_id"][0] ^= 1
    save_file(packed, handle)
    with pytest.raises(ValueError, match="SpecZip codebook ID"):
        dataset[0]
    assert handle.exists()
    assert not dataset.transfer._pending
    assert not (tmp_path / "hs_0.safetensors").exists()


def test_write_failure_keeps_source_and_removes_partial_cache(
    tmp_path, sample, monkeypatch
):
    dataset, handle = _online_dataset(tmp_path, sample, monkeypatch)

    def fail(payload, path):
        Path(path).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr("hs_connectors.cache_io.save_file", fail)
    with pytest.raises(OSError, match="disk full"):
        dataset[0]
    assert handle.exists()
    assert not dataset.transfer._pending
    assert not list(tmp_path.glob("*.tmp"))
    assert not (tmp_path / "hs_0.safetensors").exists()


@pytest.mark.parametrize("changed", ["token_ids", "hidden_states", "teacher", "scale"])
@pytest.mark.parametrize("prepacked", [False, True])
def test_overlapping_workers_cannot_replace_a_conflicting_row(
    tmp_path, sample, changed, prepacked
):
    handles = [str(tmp_path / f"request-{idx}.safetensors") for idx in range(3)]
    codec = SpecZipCodec.load(tmp_path / "speczip.safetensors")
    transfers = [SpecZipTransfer(tmp_path) for _ in handles]
    for idx, (handle, transfer) in enumerate(zip(handles, transfers, strict=True)):
        if idx == 2:
            # Flipping signs changes FP8 codes only. Doubling magnitudes
            # changes the per-token scales alone for this nonzero sample.
            if changed == "teacher":
                sample["hidden_states"][:, -1].neg_()
            elif changed == "scale":
                sample["hidden_states"][:, -1].mul_(2)
            else:
                sample[changed] += 1
        save_file(codec.encode(sample) if prepacked else sample, handle)
        transfer.get_generated(handle)
    transfers[0].cache(handles[0], 1)
    transfers[1].cache(handles[1], 1)
    assert not Path(handles[0]).exists()
    assert not Path(handles[1]).exists()
    with pytest.raises(ValueError, match="Conflicting"):
        transfers[2].cache(handles[2], 1)
    assert Path(handles[2]).exists()
    cached = transfers[0].get_cached(1)
    assert cached is not None
    assert torch.equal(cached["token_ids"], torch.arange(8))
    assert not list(tmp_path.glob("*.tmp"))
