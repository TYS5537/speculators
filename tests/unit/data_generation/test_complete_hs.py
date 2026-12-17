import asyncio
import threading
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import torch
from hs_connectors.speczip import SpecZipCodec
from safetensors.torch import save_file

from speculators.data_generation import complete_hs

IDS = [30, 40, 50, 60]
SHAPE = (3, 4)


@pytest.fixture(scope="module")
def codec():
    calibration = torch.randn(128, *SHAPE, generator=torch.Generator().manual_seed(0))
    return SpecZipCodec.fit(lambda: [calibration.bfloat16()])


@pytest.fixture
def params(tmp_path):
    spool = tmp_path / "spool"
    spool.mkdir()
    work = tmp_path / "stage"
    work.mkdir()
    return {
        "spool": spool,
        "work": work,
        "codec": None,
        "timeout": 5,
        "replay": AsyncMock(side_effect=AssertionError("Unexpected replay")),
        "expected_shape": SHAPE,
    }


def _payload(ids=IDS, codec=None):
    sample = {
        "token_ids": torch.tensor(ids),
        "hidden_states": torch.randn(len(ids), *SHAPE).bfloat16(),
    }
    return sample if codec is None else codec.encode(sample)


def _response(path):
    return {"kv_transfer_params": {"hidden_states_path": str(path)}}


def _run(path, params):
    return asyncio.run(complete_hs.collect_complete_hs(_response(path), IDS, **params))


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("need_replay", [False, True])
def test_collect_intact_files(params, codec, packed, need_replay):
    codec = params["codec"] = codec if packed else None
    path = params["spool"] / "request.safetensors"
    save_file(_payload(IDS[:-1] if need_replay else IDS, codec), path)
    expected = path.read_bytes()

    async def replay(tokens):
        nonlocal expected
        assert not list(params["spool"].iterdir())
        save_file(_payload(tokens, codec), path)
        expected = path.read_bytes()
        return {**_response(path), "choices": [{"prompt_token_ids": tokens}]}

    params["replay"] = AsyncMock(side_effect=replay)
    target, used_replay = _run(path, params)
    assert used_replay is need_replay
    if need_replay:
        params["replay"].assert_awaited_once_with(IDS)
    else:
        params["replay"].assert_not_awaited()
    assert not list(params["spool"].iterdir())
    assert list(params["work"].iterdir()) == [Path(target)]
    assert Path(target).read_bytes() == expected


@pytest.mark.parametrize("ids", [IDS[:-2], IDS + [70], [30, 0, 50], [30, 40, 50, 0]])
def test_reject_misaligned_ids_before_replay(params, ids):
    path = params["spool"] / "request.safetensors"
    save_file(_payload(ids), path)
    with pytest.raises(ValueError):
        _run(path, params)
    assert not list(params["spool"].iterdir())
    assert not list(params["work"].iterdir())


@pytest.mark.parametrize("case", ["nan", "shape", "count", "dtype", "codec", "corrupt"])
def test_reject_damaged_prefix_before_replay(params, codec, case):
    path = params["spool"] / "request.safetensors"
    sample = _payload(IDS[:-1])
    hs = sample["hidden_states"]
    if case == "nan":
        hs[-1, -1, -1] = torch.nan
    elif case == "shape":
        params["expected_shape"] = (1, 2)
    elif case == "count":
        sample["hidden_states"] = hs[:-1]
    elif case == "dtype":
        sample["hidden_states"] = hs.float()
    elif case == "codec":
        params["codec"] = codec
        sample = codec.encode(sample)
        sample["speczip_id"] = sample["speczip_id"] ^ 1
    save_file(sample, path)
    if case == "corrupt":
        path.write_bytes(b"truncated")
    with pytest.raises(ValueError):
        _run(path, params)
    assert not list(params["spool"].iterdir())
    assert not list(params["work"].iterdir())


@pytest.mark.parametrize("case", ["short", "ids", "metadata"])
def test_replay_requires_all_original_tokens(params, case):
    path = params["spool"] / "request.safetensors"
    second = params["spool"] / "replay.safetensors"
    save_file(_payload(IDS[:-1]), path)
    ids = {"short": IDS[:-1], "ids": IDS[:-1] + [0], "metadata": IDS}[case]
    save_file(_payload(ids), second)
    prompt = IDS[:-1] if case == "metadata" else IDS
    params["replay"] = AsyncMock(
        return_value={**_response(second), "choices": [{"prompt_token_ids": prompt}]}
    )
    with pytest.raises(ValueError):
        _run(path, params)
    params["replay"].assert_awaited_once_with(IDS)
    assert not list(params["spool"].iterdir())
    assert not list(params["work"].iterdir())


@pytest.mark.parametrize(
    "name",
    ["../other.safetensors", "speczip.safetensors", "hs_0.safetensors", "other.txt"],
)
def test_unsafe_path_preserves_file_and_lock(params, name):
    path = params["spool"] / name
    path.touch()
    lock = Path(f"{path}.lock")
    lock.touch()
    with pytest.raises(ValueError, match="Unsafe"):
        _run(path, params)
    assert path.exists()
    assert lock.exists()


@pytest.mark.parametrize("suffix", ["", ".lock"])
@pytest.mark.parametrize("symbolic", [False, True])
def test_reject_spool_links(params, suffix, symbolic):
    path = params["spool"] / "request.safetensors"
    outside = params["spool"].parent / "other.safetensors"
    outside.touch()
    link = Path(f"{path}{suffix}")
    if symbolic:
        try:
            link.symlink_to(outside)
        except OSError:
            pytest.skip("Symlink creation is unavailable")
    else:
        link.hardlink_to(outside)
    with pytest.raises(ValueError, match="Unsafe"):
        _run(path, params)
    assert link.samefile(outside)
    assert outside.exists()


def test_concurrent_duplicate_samples_get_distinct_files(params):
    paths = [params["spool"] / f"request-{i}.safetensors" for i in range(4)]
    for path in paths:
        save_file(_payload(), path)
    originals = [path.read_bytes() for path in paths]

    async def collect():
        return await asyncio.gather(
            *(
                complete_hs.collect_complete_hs(_response(p), IDS, **params)
                for p in paths
            )
        )

    staged = [Path(result[0]) for result in asyncio.run(collect())]
    assert len(set(staged)) == len(paths)
    assert [p.read_bytes() for p in staged] == originals
    assert not list(params["spool"].iterdir())


def test_cancel_during_publication_leaves_no_orphan(params, monkeypatch):
    path = params["spool"] / "request.safetensors"
    save_file(_payload(), path)
    ready, release = threading.Event(), threading.Event()
    publish = complete_hs.publish_packed

    def paused_publish(source, target):
        ready.set()
        assert release.wait(timeout=3)
        publish(source, target)

    async def collect():
        task = asyncio.create_task(
            complete_hs.collect_complete_hs(_response(path), IDS, **params)
        )
        try:
            assert await asyncio.to_thread(ready.wait, 2)
            task.cancel()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    monkeypatch.setattr(complete_hs, "publish_packed", paused_publish)
    asyncio.run(collect())
    assert not list(params["spool"].iterdir())
    assert not list(params["work"].iterdir())


def test_missing_paths(params):
    with pytest.raises(ValueError, match="hidden_states_path"):
        asyncio.run(complete_hs.collect_complete_hs({}, IDS, **params))
    with pytest.raises(FileNotFoundError):
        _run(params["spool"] / "missing.safetensors", params)


@pytest.mark.parametrize("blocked", [False, True])
def test_wait_for_producer_before_opening(params, monkeypatch, blocked):
    path = params["spool"] / "request.safetensors"
    lock = Path(f"{path}.lock")
    lock.touch()

    async def wait(handle, timeout):
        assert handle == str(lock)
        assert timeout == params["timeout"]
        if blocked:
            raise TimeoutError
        save_file(_payload(), path)
        await asyncio.to_thread(lock.unlink)

    monkeypatch.setattr(complete_hs, "wait_for_lock_async", wait)
    if blocked:
        path.touch()
        with pytest.raises(TimeoutError):
            _run(path, params)
        assert path.exists()
        assert lock.exists()
    else:
        target, used_replay = _run(path, params)
        assert Path(target).is_file()
        assert not used_replay
        assert not list(params["spool"].iterdir())
