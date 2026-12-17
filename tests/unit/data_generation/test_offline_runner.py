"""Both offline entrypoint policies retain their request and cache contracts."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from datasets import Dataset, load_from_disk
from hs_connectors.speczip import SpecZipCodec
from hs_connectors.transfer import FileTransfer, SpecZipTransfer
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from speculators.data_generation import offline_runner as runner
from speculators.train.data import ArrowDataset


def _payload():
    return {
        "token_ids": torch.tensor([1, 2]),
        "hidden_states": torch.ones(2, 3, 4, dtype=torch.bfloat16),
    }


def _row(*, media=False, continuation=None):
    row = {"input_ids": torch.tensor([1, 2])}
    if media:
        row["messages"] = [{"role": "user", "content": [{"type": "text", "text": "x"}]}]
    if continuation is not None:
        row["continue_final_message"] = continuation
    return row


def _args(directory, **overrides):
    return SimpleNamespace(
        **(
            {
                "model": "target",
                "endpoint": "http://fixture/v1",
                "preprocessed_data": str(directory),
                "output": str(directory / "cache"),
                "max_samples": None,
                "concurrency": 2,
                "validate_outputs": True,
                "request_timeout": 23,
                "max_retries": 3,
                "fail_on_error": False,
                "max_consecutive_errors": None,
                "world_size": 1,
                "rank": 0,
            }
            | overrides
        )
    )


class _Progress:
    def __init__(self, **_kwargs):
        self.count = 0
        self.postfixes = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def update(self, count):
        self.count += count

    def set_postfix(self, postfix, **_kwargs):
        self.postfixes.append(postfix)


def _service(monkeypatch, model_ids=("target",)):
    models = SimpleNamespace(
        list=AsyncMock(
            return_value=SimpleNamespace(
                data=[SimpleNamespace(id=name) for name in model_ids]
            )
        )
    )

    class Client:
        async def __aenter__(self):
            return SimpleNamespace(models=models)

        async def __aexit__(self, *_args):
            return False

    factory = Mock(return_value=Client())
    monkeypatch.setattr(runner.openai, "AsyncOpenAI", factory)
    progress = _Progress()
    monkeypatch.setattr(runner, "tqdm", Mock(return_value=progress))
    return factory, progress


def _codec(tmp_path, teacher="bf16"):
    hs = torch.arange(48, dtype=torch.bfloat16).reshape(4, 3, 4)
    codec = SpecZipCodec.fit(
        lambda: [hs], escape_fraction=0, teacher_compression=teacher
    )
    codec.save(tmp_path / "producer.safetensors")
    return codec


@pytest.mark.parametrize("packed", [False, True])
def test_plain_arrow_generation_resume_and_training(tmp_path, monkeypatch, packed):
    data = tmp_path / "data"
    row = {"input_ids": [1, 2], "loss_mask": [0, 1], "seq_len": 2}
    Dataset.from_list([row]).save_to_disk(str(data))
    dataset = load_from_disk(str(data))
    assert isinstance(dataset[0]["input_ids"], list)

    factory, _ = _service(monkeypatch)
    args = _args(tmp_path, preprocessed_data=str(data))
    sample = _payload()
    if packed:
        sample = _codec(tmp_path).encode(sample)
        args.speczip_codec = str(tmp_path / "producer.safetensors")
    source = tmp_path / "response.safetensors"
    save_file(sample, source)
    generate = AsyncMock(return_value=str(source))
    monkeypatch.setattr(runner, "generate_hidden_states_async", generate)

    asyncio.run(runner.run_generation(args, dataset))
    assert generate.await_args.args[2] == {"idx": 0, "input_ids": [1, 2]}
    asyncio.run(runner.run_generation(args, dataset))
    factory.assert_called_once()
    generate.assert_awaited_once()

    transfer = SpecZipTransfer if packed else FileTransfer
    training = ArrowDataset(
        max_len=8,
        datapath=str(data),
        transfer=transfer(tmp_path / "cache"),
        on_missing="raise",
    )
    batch = training[0]
    assert batch["input_ids"].tolist() == row["input_ids"]
    assert batch["loss_mask"].tolist() == row["loss_mask"]
    assert training.data[0] == row


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize(
    ("dataset", "packed", "output", "expected"),
    [
        ("open_perfectblend_qwen3_4b_700k", True, None, "zipped_hs/qwen3_4b_700k"),
        ("qwen3_4b_700k", True, None, "zipped_hs/qwen3_4b_700k"),
        ("qwen3_4b_700k", True, "custom", "custom"),
        ("qwen3_4b_700k", False, None, "data/qwen3_4b_700k/hidden_states"),
        ("other", True, None, "data/other/hidden_states"),
    ],
)
def test_offline_output_directory(
    tmp_path, monkeypatch, legacy, dataset, packed, output, expected
):
    monkeypatch.chdir(tmp_path)
    _service(monkeypatch)
    source = tmp_path / "response.safetensors"
    sample = _payload()
    if packed:
        sample = _codec(tmp_path).encode(sample)
    save_file(sample, source)
    monkeypatch.setattr(
        runner, "generate_hidden_states_async", AsyncMock(return_value=str(source))
    )
    args = _args(
        tmp_path,
        preprocessed_data=f"data/{dataset}/",
        output=output,
        speczip_codec="producer.safetensors" if packed else None,
    )
    asyncio.run(runner.run_generation(args, [_row()], legacy=legacy))
    assert (tmp_path / expected / "hs_0.safetensors").is_file()
    assert (tmp_path / expected / "speczip.safetensors").is_file() == packed


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("teacher", ["bf16", "fp8"])
def test_speczip_generation_and_resume_without_pca(
    tmp_path, monkeypatch, legacy, teacher
):
    factory, progress = _service(monkeypatch)
    codec = _codec(tmp_path, teacher)
    codebook = tmp_path / "producer.safetensors"
    args = _args(tmp_path, validate_outputs=False, speczip_codec=str(codebook))
    sources = [tmp_path / f"server-{idx}.safetensors" for idx in range(2)]
    save_file(codec.encode(_payload()), sources[0], metadata={"producer": "vllm"})
    original = sources[0].read_bytes()
    long = codec.encode(
        {
            "token_ids": torch.tensor([1, 2, 3]),
            "hidden_states": torch.arange(36, dtype=torch.bfloat16).reshape(3, 3, 4),
        }
    )
    save_file(long, sources[1])
    lock_path = str(sources[0]) + ".lock"
    (tmp_path / "server-0.safetensors.lock").touch()
    wait = AsyncMock()
    monkeypatch.setattr(runner, "wait_for_lock_async", wait)
    load = Mock(wraps=SpecZipCodec.load)
    monkeypatch.setattr(SpecZipCodec, "load", load)
    for method in ("decode", "encode"):
        monkeypatch.setattr(SpecZipCodec, method, Mock(side_effect=AssertionError))

    async def generate(_client, _model, item, **_kwargs):
        return str(sources[item["idx"]])

    monkeypatch.setattr(runner, "generate_hidden_states_async", generate)
    rows = [_row(), _row(media=True)]
    asyncio.run(runner.run_generation(args, rows, legacy=legacy))
    if not legacy:
        assert "wait" in progress.postfixes[-1]
    wait.assert_awaited_once_with(lock_path, timeout=args.request_timeout)
    load.assert_called_once()
    assert not any(path.exists() for path in sources)
    cache = tmp_path / "cache"
    marker = cache / "speczip.safetensors"
    assert marker.read_bytes() == codebook.read_bytes()
    assert (cache / "hs_0.safetensors").read_bytes() == original
    expected = codec.prepare_for_cache(long, [1, 2], allow_prefix=True)
    actual = load_file(cache / "hs_1.safetensors")
    assert actual.keys() == expected.keys()
    assert all(torch.equal(actual[key], expected[key]) for key in expected)

    args.validate_outputs = True
    load.reset_mock()
    args.speczip_codec = str(marker)
    # Every requested row gets full validation, including its codebook ID.
    monkeypatch.setattr(runner, "_check_id", Mock(side_effect=AssertionError))
    asyncio.run(runner.run_generation(args, rows, legacy=legacy))
    load.assert_called_once_with(marker)
    factory.assert_called_once()


def test_shutdown_propagates_producer_error_with_full_queue():
    async def run():
        queue = asyncio.Queue(maxsize=1)
        queue.put_nowait({"idx": 0})
        cancel = asyncio.Event()

        async def reject():
            await asyncio.sleep(0)
            cancel.set()
            raise ValueError("SpecZip codebook mismatch")

        workers = [asyncio.create_task(reject())]
        await asyncio.wait_for(runner.shutdown_workers(workers, queue, cancel), 2)

    with pytest.raises(ValueError, match="SpecZip codebook mismatch"):
        asyncio.run(run())


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("failure", ["raw", "packed", "wrong-codec", "wrong-tokens"])
def test_speczip_producer_misconfiguration_is_fatal_without_validation(
    tmp_path, monkeypatch, legacy, failure
):
    _service(monkeypatch)
    codec = _codec(tmp_path)
    args = _args(tmp_path, validate_outputs=False)
    if failure != "packed":
        args.speczip_codec = str(tmp_path / "producer.safetensors")
    sample = _payload() if failure == "raw" else codec.encode(_payload())
    if failure == "wrong-codec":
        sample["speczip_id"][0] ^= 1
    if failure == "wrong-tokens":
        sample["token_ids"][0] += 1
    source = tmp_path / "response.safetensors"
    save_file(sample, source)
    original = source.read_bytes()
    monkeypatch.setattr(
        runner, "generate_hidden_states_async", AsyncMock(return_value=str(source))
    )
    with pytest.raises(ValueError, match="SpecZip"):
        asyncio.run(runner.run_generation(args, [_row()], legacy=legacy))
    assert source.read_bytes() == original
    assert not list((tmp_path / "cache").glob("hs_*.safetensors"))


@pytest.mark.parametrize("legacy", [True, False])
def test_validated_text_retains_each_entrypoints_publication_policy(tmp_path, legacy):
    source, target = tmp_path / "server.safetensors", tmp_path / "hs_0.safetensors"
    payload = _payload()
    save_file(payload, source, metadata={"fixture": "original server artifact"})
    original = source.read_bytes()
    runner.validate_and_publish(
        str(source), target, {"input_ids": [1, 2]}, True, legacy=legacy
    )
    assert not source.exists()
    assert all(
        torch.equal(load_file(target)[key], tensor) for key, tensor in payload.items()
    )
    with safe_open(target, framework="pt") as artifact:
        assert artifact.metadata() == (
            {"fixture": "original server artifact"} if legacy else None
        )
    if legacy:
        assert target.read_bytes() == original


@pytest.mark.parametrize("legacy", [True, False])
def test_resume_rank_partition_message_flags_and_sdk_retries(
    tmp_path, monkeypatch, legacy
):
    args = _args(tmp_path, world_size=2)
    cache = tmp_path / "cache"
    cache.mkdir()
    save_file(_payload(), cache / "hs_0.safetensors")
    preserved = (cache / "hs_0.safetensors").read_bytes()
    (cache / "hs_1.safetensors").write_bytes(b"bad local artifact")
    (cache / "hs_4.safetensors").write_bytes(b"other rank")
    dataset = [_row(), _row(media=True), _row(media=True, continuation=True)] * 2
    factory, progress = _service(monkeypatch)
    calls = []
    in_flight = maximum = 0

    async def generate(_client, model, item, **kwargs):
        nonlocal in_flight, maximum
        calls.append((model, item.copy(), kwargs))
        in_flight += 1
        maximum = max(maximum, in_flight)
        await asyncio.sleep(0)
        source = tmp_path / f"server-{item['idx']}.safetensors"
        save_file(_payload(), source)
        in_flight -= 1
        return str(source)

    monkeypatch.setattr(runner, "generate_hidden_states_async", generate)
    asyncio.run(runner.run_generation(args, dataset, legacy=legacy))
    factory.assert_called_once_with(
        base_url=args.endpoint, api_key="EMPTY", max_retries=0
    )
    assert sorted(item["idx"] for _, item, _ in calls) == [1, 2]
    for model, item, kwargs in calls:
        assert model == "target"
        assert kwargs == {"timeout": 23, "max_retries": 3}
        assert item["messages"] == dataset[item["idx"]]["messages"]
        if item["idx"] == 2:
            assert item["continue_final_message"] is True
        elif legacy:
            assert item["continue_final_message"] is False
        else:
            assert "continue_final_message" not in item
    assert maximum <= args.concurrency
    assert progress.count == 2
    assert bool(progress.postfixes) is not legacy
    assert (cache / "hs_0.safetensors").read_bytes() == preserved
    assert (cache / "hs_4.safetensors").read_bytes() == b"other rank"
    assert (
        next(cache.glob("hs_1.safetensors.invalid-*")).read_bytes()
        == b"bad local artifact"
    )
    assert sorted(path.name for path in cache.glob("hs_*.safetensors")) == [
        "hs_0.safetensors",
        "hs_1.safetensors",
        "hs_2.safetensors",
        "hs_4.safetensors",
    ]


@pytest.mark.parametrize("legacy", [True, False])
def test_consecutive_failures_abort_a_full_queue_without_hanging(
    tmp_path, monkeypatch, legacy
):
    args = _args(tmp_path, concurrency=1, max_consecutive_errors=1)
    _service(monkeypatch)
    calls = []

    async def fail(_client, _model, item, **_kwargs):
        calls.append(item["idx"])
        raise RuntimeError("target unavailable")

    monkeypatch.setattr(runner, "generate_hidden_states_async", fail)

    async def run():
        await asyncio.wait_for(
            runner.run_generation(args, [_row()] * 50, legacy=legacy), timeout=3
        )

    with pytest.raises(RuntimeError, match="1 consecutive samples"):
        asyncio.run(run())
    assert len(calls) < 50
    assert not list((tmp_path / "cache").glob("hs_*.safetensors"))


@pytest.mark.parametrize("legacy", [True, False])
def test_success_resets_shared_failure_counter(tmp_path, monkeypatch, legacy):
    calls = []

    async def generate(_client, _model, item, **_kwargs):
        calls.append(item["idx"])
        if item["idx"] != 1:
            raise ValueError("bad response")
        source = tmp_path / "server.safetensors"
        save_file(_payload(), source)
        return str(source)

    monkeypatch.setattr(runner, "generate_hidden_states_async", generate)
    progress = _Progress()
    skipped = []

    async def run():
        queue = asyncio.Queue()
        for index in range(3):
            queue.put_nowait({"idx": index, "input_ids": [1, 2]})
        queue.put_nowait(None)
        await runner.worker(
            None,
            "target",
            queue,
            progress,
            asyncio.Semaphore(1),
            asyncio.Semaphore(1),
            tmp_path,
            True,
            None,
            0,
            False,
            skipped,
            asyncio.Event(),
            runner.FailureTracker(2),
            legacy=legacy,
        )
        await asyncio.wait_for(queue.join(), timeout=1)

    asyncio.run(run())
    assert calls == [0, 1, 2]
    assert skipped == [0, 2]
    assert progress.count == 3
    assert (tmp_path / "hs_1.safetensors").is_file()


@pytest.mark.parametrize(
    ("legacy", "error"), [(True, IndexError), (False, RuntimeError)]
)
def test_empty_model_list_retains_entrypoint_error(
    tmp_path, monkeypatch, legacy, error
):
    _service(monkeypatch, model_ids=())
    with pytest.raises(error):
        asyncio.run(runner.run_generation(_args(tmp_path), [_row()], legacy=legacy))


@pytest.mark.parametrize("legacy", [True, False])
def test_cancellation_during_validation_preserves_publication_boundary(
    tmp_path, monkeypatch, legacy
):
    source = tmp_path / "server.safetensors"
    save_file(_payload(), source)
    entered, release = threading.Event(), threading.Event()
    validate = runner._validated_payload

    def paused_validation(*args, **kwargs):
        entered.set()
        if not release.wait(timeout=3):
            raise TimeoutError("test validation was never released")
        return validate(*args, **kwargs)

    monkeypatch.setattr(runner, "_validated_payload", paused_validation)
    monkeypatch.setattr(
        runner, "generate_hidden_states_async", AsyncMock(return_value=str(source))
    )

    async def run():
        queue = asyncio.Queue()
        queue.put_nowait({"idx": 0, "input_ids": [1, 2]})
        task = asyncio.create_task(
            runner.worker(
                None,
                "target",
                queue,
                _Progress(),
                asyncio.Semaphore(1),
                asyncio.Semaphore(1),
                tmp_path,
                True,
                None,
                0,
                False,
                [],
                asyncio.Event(),
                None,
                legacy=legacy,
            )
        )
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.wait_for(queue.join(), timeout=1)
        finally:
            release.set()

    # asyncio.run waits for the released executor thread to finish, including any
    # publication that the CLI intentionally performs in that same thread.
    asyncio.run(run())
    assert source.exists() is legacy
    assert (tmp_path / "hs_0.safetensors").exists() is not legacy
