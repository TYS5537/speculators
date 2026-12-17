"""Invalid hidden states must never become a reusable training cache."""

import asyncio
import errno
import importlib.util
import shutil
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from hs_connectors.speczip import SpecZipCodec
from hs_connectors.topk_projection import TopKProjector
from safetensors.torch import save_file

from speculators.data_generation import offline_runner
from speculators.data_generation.offline_args import parse_args

ROOT = Path(__file__).parents[3]


@pytest.fixture
def offline():
    path = ROOT / "src/speculators/data_generation/offline.py"
    spec = importlib.util.spec_from_file_location("hs_cache_offline", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _payload():
    return {
        "token_ids": torch.tensor([1, 2]),
        "hidden_states": torch.ones(2, 3, 4, dtype=torch.bfloat16),
    }


@pytest.mark.parametrize("bad_value", [torch.nan, torch.inf, -torch.inf])
def test_nonfinite_states_are_rejected(offline, bad_value):
    data = _payload()
    data["hidden_states"][0, 0, 0] = bad_value
    with pytest.raises(ValueError, match="NaN/Inf"):
        offline.check_hidden_states(data, [1, 2])


@pytest.mark.parametrize("shape", [(2, 4), (2, 0, 4), (2, 3, 0), (1, 3, 4)])
def test_invalid_hidden_shapes_are_rejected(offline, shape):
    data = _payload()
    data["hidden_states"] = torch.ones(shape)
    with pytest.raises(ValueError, match="shape|Sequence length"):
        offline.check_hidden_states(data, [1, 2])


def test_teacher_only_payload_remains_valid(offline):
    data = _payload()
    data["hidden_states"] = data["hidden_states"][:, -1:]
    offline.check_hidden_states(data, [1, 2])


def test_existing_bad_cache_is_preserved_and_reenters_generation(offline, tmp_path):
    data = _payload()
    data["hidden_states"][0, 0, 0] = torch.nan
    bad = tmp_path / "hs_0.safetensors"
    save_file(data, bad)
    original_bytes = bad.read_bytes()
    good = tmp_path / "hs_1.safetensors"
    save_file(_payload(), good)
    good_bytes = good.read_bytes()
    dataset = [{"input_ids": torch.tensor([1, 2])}] * 2

    valid = offline.validate_existing_hidden_states(tmp_path, dataset, [0, 1])

    assert valid == [1]
    assert not bad.exists()
    quarantined = list(tmp_path.glob("hs_0.safetensors.invalid-*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_bytes() == original_bytes
    assert good.read_bytes() == good_bytes
    existing = offline.get_existing_hidden_state_indices(tmp_path)
    assert existing == [1]
    assert offline.get_indices_to_process(2, None, existing, 1, 0) == [0]


def test_only_requested_cache_rows_are_inspected(offline, tmp_path):
    # Another rank's file can be invalid without this rank touching it.
    untouched = tmp_path / "hs_1.safetensors"
    untouched.write_bytes(b"other rank's incomplete cache")
    save_file(_payload(), tmp_path / "hs_0.safetensors")
    valid = offline.validate_existing_hidden_states(
        tmp_path, [{"input_ids": torch.tensor([1, 2])}], [0]
    )
    assert valid == [0]
    assert untouched.read_bytes() == b"other rank's incomplete cache"
    assert not list(tmp_path.glob("*.invalid-*"))


def test_corrupt_safetensors_are_quarantined_not_deleted(offline, tmp_path):
    bad = tmp_path / "hs_0.safetensors"
    bad.write_bytes(b"incomplete safetensors")
    assert (
        offline.validate_existing_hidden_states(
            tmp_path, [{"input_ids": torch.tensor([1, 2])}], [0]
        )
        == []
    )
    quarantined = next(tmp_path.glob("*.invalid-*"))
    assert quarantined.read_bytes() == b"incomplete safetensors"


@pytest.fixture(params=["bf16", "fp8"])
def speczip_cache(tmp_path, request):
    states = torch.arange(48, dtype=torch.bfloat16).reshape(4, 3, 4)
    codec = SpecZipCodec.fit(
        lambda: [states], escape_fraction=0, teacher_compression=request.param
    )
    codec.save(tmp_path / "speczip.safetensors")
    for index in range(2):
        save_file(codec.encode(_payload()), tmp_path / f"hs_{index}.safetensors")
    return tmp_path


def test_speczip_validation_reuses_codebook_without_decode(offline, speczip_cache):
    dataset = [{"input_ids": torch.tensor([1, 2])}] * 2
    with (
        patch.object(SpecZipCodec, "load", wraps=SpecZipCodec.load) as load,
        patch.object(SpecZipCodec, "decode", side_effect=AssertionError),
    ):
        validate = partial(
            offline.validate_existing_hidden_states, speczip_cache, dataset
        )
        assert validate([]) == []
        load.assert_not_called()
        assert validate([0, 1]) == [0, 1]
        load.assert_called_once_with(speczip_cache / "speczip.safetensors")


@pytest.mark.parametrize("missing", [True, False])
def test_speczip_codebook_errors_preserve_packed_rows(offline, speczip_cache, missing):
    codebook = speczip_cache / "speczip.safetensors"
    if missing:
        codebook.unlink()
    else:
        SpecZipCodec.fit(lambda: [_payload()["hidden_states"]], ratio=8).save(codebook)
    row = speczip_cache / "hs_0.safetensors"
    before = row.read_bytes()
    with pytest.raises((FileNotFoundError, ValueError), match="speczip|SpecZip"):
        offline.validate_existing_hidden_states(
            speczip_cache, [{"input_ids": torch.tensor([1, 2])}], [0]
        )
    assert row.read_bytes() == before
    assert not list(speczip_cache.glob("*.invalid-*"))


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("missing", [True, False])
def test_generation_rejects_speczip_cache_before_resume(speczip_cache, legacy, missing):
    if missing:
        (speczip_cache / "speczip.safetensors").unlink()
    args = parse_args(["--output", str(speczip_cache)])
    args.validate_outputs = not missing
    with pytest.raises(
        ValueError, match=r"separate raw .*scripts/hs_compression/speczip\.py"
    ):
        asyncio.run(offline_runner.run_generation(args, [{}] * 3, legacy=legacy))
    assert not list(speczip_cache.glob("*.invalid-*"))


def test_publication_rechecks_speczip_marker(speczip_cache):
    source = speczip_cache / "response.safetensors"
    save_file(_payload(), source)
    target = speczip_cache / "hs_0.safetensors"
    before = target.read_bytes()
    with pytest.raises(ValueError, match="SpecZip"):
        offline_runner.publish_hidden_states(str(source), target)
    assert source.is_file()
    assert target.read_bytes() == before


@pytest.mark.parametrize("conflict", [False, True])
def test_competing_speczip_rank_cannot_clobber_marker(
    speczip_cache, monkeypatch, conflict
):
    codebook = speczip_cache / "speczip.safetensors"
    cache = speczip_cache / "destination"
    cache.mkdir()
    marker = cache / codebook.name
    winner = codebook.read_bytes()
    if conflict:
        other = speczip_cache / "other.safetensors"
        SpecZipCodec.fit(lambda: [_payload()["hidden_states"]], ratio=8).save(other)
        winner = other.read_bytes()

    link = Path.hardlink_to

    def race(target, source):
        marker.write_bytes(winner)
        link(target, source)

    monkeypatch.setattr(Path, "hardlink_to", race)
    prepare = partial(offline_runner._prepare_output, cache, [], str(codebook))
    if conflict:
        with pytest.raises(ValueError, match="codebook ID mismatch"):
            prepare()
    else:
        assert prepare() is not None
    assert marker.read_bytes() == winner
    assert not list(cache.glob("*.tmp"))


@pytest.mark.parametrize("failure", ["orphan", "raw", "different", "wrong-row"])
def test_packed_resume_cannot_adopt_incompatible_rows(speczip_cache, failure):
    codebook = speczip_cache / "speczip.safetensors"
    requested = speczip_cache / "requested.safetensors"
    shutil.copyfile(codebook, requested)
    if failure == "orphan":
        codebook.unlink()
    elif failure == "raw":
        save_file(_payload(), speczip_cache / "hs_1.safetensors")
    else:
        other = SpecZipCodec.fit(lambda: [_payload()["hidden_states"]], ratio=8)
        if failure == "different":
            other.save(requested)
        else:
            save_file(other.encode(_payload()), speczip_cache / "hs_1.safetensors")
    before = {p.name: p.read_bytes() for p in speczip_cache.iterdir()}
    args = parse_args(
        ["--output", str(speczip_cache), "--speczip-codec", str(requested)]
    )
    with pytest.raises(ValueError, match="SpecZip"):
        asyncio.run(offline_runner.run_generation(args, [{}] * 3))
    assert {p.name: p.read_bytes() for p in speczip_cache.iterdir()} == before


def test_topk_publication_counts_only_aligned_tokens(tmp_path):
    hs = torch.randn(128, 3, 4, generator=torch.Generator().manual_seed(1)).bfloat16()
    codec = SpecZipCodec.fit(
        lambda: [hs],
        teacher_compression="topk",
        teacher_vocab_size=4,
        teacher_threshold=0.75,
    )
    codec.save(tmp_path / "speczip.safetensors")
    projector = TopKProjector(
        torch.ones(4, dtype=torch.bfloat16), torch.eye(4, dtype=torch.bfloat16), 1e-6
    )
    packed = codec.encode(_payload(), teacher_projector=projector)
    source = tmp_path / "response.safetensors"
    save_file(packed, source)
    stats = offline_runner.validate_and_publish(
        str(source),
        tmp_path / "hs_0.safetensors",
        {"input_ids": [1], "messages": []},
        False,
        codec=codec,
    )
    assert stats.tokens == 1
    assert stats.entries == 3
    assert stats.tail_mass == pytest.approx(0.25)


@pytest.mark.parametrize("failure", [None, "copy", "conflict"])
def test_packed_publication_preserves_source_on_failure(
    speczip_cache, monkeypatch, failure
):
    source = speczip_cache / "response.safetensors"
    original = (speczip_cache / "hs_0.safetensors").read_bytes()
    source.write_bytes(original)
    target = speczip_cache / "hs_2.safetensors"
    codec = SpecZipCodec.load(speczip_cache / "speczip.safetensors")
    link = Path.hardlink_to

    def cross_device(path, src):
        if src == source:
            raise OSError(errno.EXDEV, "Different filesystem")
        link(path, src)

    monkeypatch.setattr(Path, "hardlink_to", cross_device)
    if failure == "copy":

        def interrupted(_src, dst):
            dst.write_bytes(b"partial")
            raise OSError("interrupted")

        monkeypatch.setattr(shutil, "copyfile", interrupted)
    if failure == "conflict":
        target.write_bytes(b"winner")
    publish = partial(
        offline_runner.validate_and_publish,
        str(source),
        target,
        {"input_ids": [1, 2]},
        False,
        codec=codec,
    )
    if failure:
        with pytest.raises(OSError):
            publish()
        assert source.read_bytes() == original
        if failure == "conflict":
            assert target.read_bytes() == b"winner"
        else:
            assert not target.exists()
    else:
        publish()
        assert not source.exists()
        assert target.read_bytes() == original
    assert not list(speczip_cache.glob("*.tmp"))


def _worker(source, moves, monkeypatch, *, interrupt_copy=False):
    async def generate(*_args, **_kwargs):
        return str(source)

    def move(src, dst):
        assert dst.name.startswith(".")
        assert dst.suffix == ".tmp"
        assert not (dst.parent / "hs_0.safetensors").exists()
        moves.append((src, dst))
        if interrupt_copy:
            dst.write_bytes(b"partial interrupted copy")
            raise OSError("Copy interrupted")
        return shutil.move(src, dst)

    monkeypatch.setattr(offline_runner, "shutil", SimpleNamespace(move=move))
    monkeypatch.setattr(offline_runner, "generate_hidden_states_async", generate)
    return partial(offline_runner.worker, legacy=True)


@pytest.mark.parametrize(
    ("valid", "interrupt_copy"), [(False, False), (True, False), (True, True)]
)
def test_worker_validates_before_publishing(
    offline, tmp_path, monkeypatch, valid, interrupt_copy
):
    source = tmp_path / "response.safetensors"
    data = _payload()
    if not valid:
        data["hidden_states"][0, 0, 0] = torch.nan
    save_file(data, source)
    destination = tmp_path / "cache"
    destination.mkdir()
    moves, skipped = [], []
    worker = _worker(source, moves, monkeypatch, interrupt_copy=interrupt_copy)

    async def run():
        queue = asyncio.Queue()
        queue.put_nowait({"idx": 0, "input_ids": [1, 2]})
        queue.put_nowait(None)
        await worker(
            None,
            "target",
            queue,
            SimpleNamespace(update=lambda *_args: None),
            asyncio.Semaphore(1),
            asyncio.Semaphore(1),
            destination,
            True,
            None,
            0,
            False,
            skipped,
            asyncio.Event(),
            None,
        )
        await queue.join()

    asyncio.run(run())
    published = valid and not interrupt_copy
    assert skipped == ([] if published else [0])
    assert bool(moves) == valid
    assert (destination / "hs_0.safetensors").exists() == published
    assert source.exists() != published
    assert offline.get_existing_hidden_state_indices(destination) == (
        [0] if published else []
    )
    if interrupt_copy:
        assert (
            next(destination.glob("*.tmp")).read_bytes() == b"partial interrupted copy"
        )
