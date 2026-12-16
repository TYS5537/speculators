"""Exercise the real gather, asynchronous encode and publication on CPU."""

import importlib.util
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import ModuleType, SimpleNamespace

import pytest
import torch
from hs_connectors.speczip import SpecZipCodec
from safetensors.torch import load_file

from hs_connectors import SpecZipTransfer


class _Base:
    """The subset of vLLM's asynchronous writer API used by the connector."""

    def __init__(self, config, role, kv_cache_config):
        self._kv_transfer_config = SimpleNamespace(get_from_extra_config=config.get)
        self.use_lock = True
        self._is_tp_rank_zero = True
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._lock_fds = {}
        self._req_copy_events = {}
        self._req_futures = {}
        self.errors = []

    def register_kv_caches(self, kv_caches):
        self._kv_cache = kv_caches["states"]
        self._block_size = self._kv_cache.shape[1]

    def _submit_async_write(self, pending):
        pytest.fail("unexpected raw BF16 writer")

    def _on_write_done(self, req_id, future):
        self._req_futures.pop(req_id)
        if future.exception():
            self.errors.append(future.exception())

    def shutdown(self):
        pass


@pytest.fixture
def module(monkeypatch):
    name = (
        "vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector"
    )
    fake = ModuleType(name)
    fake.ExampleHiddenStatesConnector = _Base
    fake.extract_from_kv_cache = lambda cache, slots, n: cache[
        slots // cache.size(1), slots % cache.size(1)
    ][:n]
    monkeypatch.setitem(sys.modules, name, fake)
    path = (
        Path(__file__).resolve().parents[3]
        / "hs_connectors/src/hs_connectors/speczip_hidden_states_connector.py"
    )
    spec = importlib.util.spec_from_file_location("test_speczip_writer_impl", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture
def writer(tmp_path, module, request):
    data = torch.randn(96, 3, 8, generator=torch.Generator().manual_seed(7)).bfloat16()
    codec = SpecZipCodec.fit(
        lambda: [data],
        ratio=8,
        escape_fraction=0.0,
        teacher_compression=getattr(request, "param", "bf16"),
    )
    path = tmp_path / "speczip.safetensors"
    codec.save(path)
    config = {"speczip_codec": str(path), "speczip_queue_depth": 1}
    connector = module.SpecZipHiddenStatesConnector(config, None, None)
    connector.register_kv_caches({"states": data.view(-1, 4, 3, 8)})
    try:
        yield connector
    finally:
        connector.shutdown()


def _pending(writer, tmp_path, name="a"):
    path = tmp_path / f"{name}.safetensors"
    fd = os.open(str(path) + ".lock", os.O_CREAT | os.O_WRONLY, 0o600)
    writer._lock_fds[name] = fd
    pending = SimpleNamespace(
        req_id=name, filename=str(path), token_ids=torch.arange(6), block_ids=[2, 0]
    )
    return pending, path, fd


@pytest.mark.parametrize("writer", ["bf16", "fp8"], indirect=True)
@pytest.mark.parametrize("padded", [False, True])
def test_packed_response_round_trip(writer, tmp_path, padded):
    if padded:
        writer._kv_cache = writer._kv_cache[::2]
    pending, path, fd = _pending(writer, tmp_path)
    states = writer._kv_cache
    original = torch.cat([states[2], states[0, :2]])
    expected = writer._codec.encode(
        {"hidden_states": original, "token_ids": pending.token_ids}
    )
    writer._submit_async_write(pending)
    writer.shutdown()
    assert not writer.errors
    with pytest.raises(OSError):
        os.fstat(fd)
    assert writer._req_copy_events["a"].query()
    actual = load_file(path)
    assert "hidden_states" not in actual
    assert actual.keys() == expected.keys()
    for key, tensor in expected.items():
        assert torch.equal(actual[key].view(torch.uint8), tensor.view(torch.uint8))
    assert not list(tmp_path.glob("*.tmp"))
    # POSIX flock is unavailable on Windows. The writer has already closed the fd.
    Path(str(path) + ".lock").unlink()
    reader = SpecZipTransfer(tmp_path)
    decoded = reader.get_generated(str(path))
    reader.cache(str(path), 0)
    assert not path.exists()
    assert torch.equal(decoded["hidden_states"], reader.get_cached(0)["hidden_states"])


def test_queue_bound_and_private_snapshot(writer, tmp_path, monkeypatch):
    started, resume, attempted, gathered = Event(), Event(), Event(), Event()
    encode = writer._encode
    gather = writer._gather

    def slow_encode(sample):
        started.set()
        assert resume.wait(10)
        return encode(sample)

    def track_gather(pending):
        gathered.set()
        return gather(pending)

    first, path, fd = _pending(writer, tmp_path)
    second, _, _ = _pending(writer, tmp_path, "b")
    teacher = writer._kv_cache[2, 0, -1].clone()
    monkeypatch.setattr(writer, "_encode", slow_encode)
    writer._submit_async_write(first)
    assert started.wait(5)
    os.fstat(fd)
    assert not path.exists()
    assert writer._req_copy_events["a"].query()
    writer._kv_cache.zero_()
    monkeypatch.setattr(writer, "_gather", track_gather)

    def submit_second():
        attempted.set()
        writer._submit_async_write(second)

    with ThreadPoolExecutor(max_workers=1) as producer:
        future = producer.submit(submit_second)
        try:
            assert attempted.wait(5)
            assert not gathered.wait(0.1)
        finally:
            resume.set()
        future.result(timeout=5)
    writer.shutdown()
    assert gathered.is_set()
    assert not writer.errors
    assert torch.equal(load_file(path)["speczip_teacher"][0], teacher)


@pytest.mark.parametrize("failure", ["slots", "exists", "encode", "save", "submit"])
def test_error_releases_capacity_and_fd(writer, module, tmp_path, monkeypatch, failure):
    pending, path, fd = _pending(writer, tmp_path)

    def fail(*args):
        if failure == "save":
            Path(args[1]).write_bytes(b"partial")
        raise OSError("injected failure")

    if failure in {"encode", "save"}:
        if failure == "encode":
            monkeypatch.setattr(writer, "_encode", fail)
        else:
            monkeypatch.setattr(module, "save_file", fail)
        writer._submit_async_write(pending)
        writer.shutdown()
        assert len(writer.errors) == 1
        assert "injected failure" in str(writer.errors[0])
    else:
        if failure == "slots":
            pending.block_ids = [0]
        elif failure == "exists":
            path.write_bytes(b"old")
        else:
            monkeypatch.setattr(writer._executor, "submit", fail)
        with pytest.raises((OSError, ValueError)):
            writer._submit_async_write(pending)
    assert writer._capacity.acquire(blocking=False)
    with pytest.raises(OSError):
        os.fstat(fd)
    assert not list(tmp_path.glob("*.tmp"))
    if failure == "exists":
        assert path.read_bytes() == b"old"
    else:
        assert not path.exists()


def test_only_writer_rank_requires_valid_layout(writer, tmp_path):
    for wrong in (writer._kv_cache.float(), writer._kv_cache[:, :, :-1]):
        with pytest.raises(ValueError, match="layout"):
            writer.register_kv_caches({"states": wrong})
    writer._is_tp_rank_zero = False
    writer._codec_path = str(tmp_path / "missing")
    writer.register_kv_caches({"states": wrong})
    writer._submit_async_write(None)
    assert not writer._req_futures
