"""Shared offline HS scheduling, with explicit legacy publication policy."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple
from uuid import uuid4

import openai
import torch
from hs_connectors.cache_io import atomic_publish, publish_packed
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file, save_file
from tqdm import tqdm

from speculators.data_generation.offline import (
    align_hidden_states,
    get_existing_hidden_state_indices,
    get_indices_to_process,
    rank_indices,
    validate_existing_hidden_states,
)
from speculators.data_generation.offline_args import QWEN_4B_CACHE, validate_options
from speculators.data_generation.vllm_client import (
    generate_hidden_states_async,
    wait_for_lock_async,
)
from speculators.train.data import build_client_item

if TYPE_CHECKING:
    from hs_connectors.speczip import SpecZipCodec

logger = logging.getLogger(__name__)


class _SpecZipError(ValueError):
    """The producer and destination must agree before any more rows are saved."""


class _TopKStats(NamedTuple):
    tokens: int
    entries: int
    tail_mass: float


class FailureTracker:
    """Count consecutive failures across workers on the same asyncio loop."""

    def __init__(self, threshold: int):
        self.threshold = threshold
        self._consecutive = 0

    def record_success(self) -> None:
        self._consecutive = 0

    def record_failure(self) -> bool:
        self._consecutive += 1
        return self._consecutive >= self.threshold


def _packed_header(path: str | Path) -> bool:
    with safe_open(path, framework="pt") as header:
        keys = header.keys()
    return any(key.startswith("speczip_") for key in keys)


def _check_raw_output(directory: Path, existing: list[int] | None = None) -> None:
    """Keep offline generation separate from calibrated SpecZip caches."""
    packed = (directory / "speczip.safetensors").exists()
    if not packed and existing:
        # Preserve fast raw resume. Probe the first readable header for an
        # orphaned packed cache and leave corrupt rows to --validate-outputs.
        for index in existing:
            try:
                packed = _packed_header(directory / f"hs_{index}.safetensors")
                break
            except (FileNotFoundError, SafetensorError):
                continue
    if packed:
        raise _SpecZipError(
            f"Cannot generate raw hidden states into SpecZip cache {directory}. "
            "For a SpecZip producer pass --speczip-codec. Otherwise use a "
            "separate raw output directory and compress with "
            "scripts/hs_compression/speczip.py."
        )


def _check_id(path: Path, codec: SpecZipCodec, key: str) -> None:
    """Read only the fingerprint, without loading the PCA basis or a token row."""
    with safe_open(path, framework="pt") as header:
        keys = header.keys()
        if key not in keys or "hidden_states" in keys:
            raise _SpecZipError(f"Expected a SpecZip artifact at {path}")
        fingerprint = header.get_tensor(key)
    if fingerprint.dtype != torch.uint8 or not torch.equal(fingerprint, codec.codec_id):
        raise _SpecZipError(f"SpecZip codebook ID mismatch at {path}")


def _prepare_output(
    directory: Path, existing: list[int], codec_path: str | None
) -> SpecZipCodec | None:
    if codec_path is None:
        _check_raw_output(directory, existing)
        return None

    from hs_connectors.speczip import SpecZipCodec  # noqa: PLC0415

    requested = Path(codec_path)
    marker = directory / "speczip.safetensors"
    if marker.exists():
        codec = SpecZipCodec.load(marker)
        if not marker.samefile(requested):
            _check_id(requested, codec, "codec_id")
    else:
        if existing:
            raise _SpecZipError(
                f"Cannot install a SpecZip codebook in {directory} with existing "
                "hidden states and no speczip.safetensors. Use an empty output."
            )
        codec = SpecZipCodec.load(requested)
        try:
            with atomic_publish(marker) as temporary:
                shutil.copyfile(requested, temporary)
        except FileExistsError:
            # Another rank published its complete codebook first.
            _check_id(marker, codec, "codec_id")

    return codec


def _check_remaining_ids(
    directory: Path, codec: SpecZipCodec, existing: list[int], validated: range
) -> None:
    # Full validation already checked the fingerprint. Avoid opening the same
    # file twice on shared storage when resuming a large extraction.
    for index in existing:
        if index not in validated:
            _check_id(directory / f"hs_{index}.safetensors", codec, "speczip_id")


def publish_hidden_states(
    source: str,
    target: Path,
    prefix: dict | None = None,
    *,
    codec: SpecZipCodec | None = None,
) -> None:
    """Publish atomically, even when the source is on another filesystem."""
    if codec is not None:
        _check_id(target.parent / "speczip.safetensors", codec, "codec_id")
        publish_packed(Path(source), target, prefix)
        return
    _check_raw_output(target.parent)
    if prefix is None and _packed_header(source):
        raise _SpecZipError("SpecZip producer requires --speczip-codec")
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    if prefix is None:
        shutil.move(source, temporary)
    else:
        save_file(prefix, temporary)
    temporary.replace(target)
    if prefix is not None:
        Path(source).unlink()


def _validated_payload(
    source: str,
    item: dict,
    validate: bool,
    *,
    legacy: bool,
    codec: SpecZipCodec | None = None,
) -> tuple[dict | None, _TopKStats | None]:
    allow_prefix = item.get("messages") is not None if legacy else "messages" in item
    if codec is not None:
        try:
            sample = load_file(source)
            prepared = codec.prepare_for_cache(
                sample, item["input_ids"], allow_prefix=allow_prefix
            )
        except (KeyError, ValueError, RuntimeError, SafetensorError) as exc:
            raise _SpecZipError(f"Invalid SpecZip response at {source}: {exc}") from exc
        # Keep just three counters for intact responses. Release the complete
        # mapping before linking the file, without re-opening it for statistics.
        topk = None
        if "speczip_teacher_offsets" in prepared:
            topk = _TopKStats(
                len(prepared["token_ids"]),
                prepared["speczip_teacher_ids"].numel(),
                prepared["speczip_teacher_tail"].sum(dtype=torch.float64).item(),
            )
        return (None if prepared is sample else prepared), topk
    loaded = None
    if validate or allow_prefix:
        sample = load_file(source)
        if any(key.startswith("speczip_") for key in sample):
            raise _SpecZipError("SpecZip producer requires --speczip-codec")
        loaded = align_hidden_states(
            sample, item["input_ids"], allow_prefix=allow_prefix
        )
        if legacy and not allow_prefix:
            loaded = None  # Legacy validated text is moved, not reserialized.
    return loaded, None


def validate_and_publish(
    source: str,
    target: Path,
    item: dict,
    validate: bool,
    *,
    legacy: bool = False,
    codec: SpecZipCodec | None = None,
) -> _TopKStats | None:
    """Validate before publication; keep legacy text artifacts byte-for-byte."""
    payload, topk = _validated_payload(
        source, item, validate, legacy=legacy, codec=codec
    )
    publish_hidden_states(source, target, payload, codec=codec)
    return topk


async def worker(
    client,
    model: str,
    queue: asyncio.Queue[dict[str, Any] | None],
    pbar: tqdm,
    vllm_semaphore: asyncio.Semaphore,
    write_semaphore: asyncio.Semaphore,
    hidden_states_output_dir: Path,
    validate_outputs: bool,
    request_timeout: float | None,
    max_retries: int,
    fail_on_error: bool,
    skipped_indices: list[int],
    cancel_event: asyncio.Event,
    failure_tracker: FailureTracker | None,
    stats: dict[str, Any] | None = None,
    *,
    legacy: bool = False,
    log: logging.Logger = logger,
    codec: SpecZipCodec | None = None,
) -> None:
    """Generate and publish queued samples, retaining failed source artifacts."""
    while True:
        item = await queue.get()
        if item is None:
            queue.task_done()
            return
        idx = item["idx"]
        if cancel_event.is_set():
            queue.task_done()
            continue
        target = hidden_states_output_dir / f"hs_{idx}.safetensors"
        topk = None
        try:
            async with vllm_semaphore:
                started = time.perf_counter() if stats is not None else 0
                source = await generate_hidden_states_async(
                    client,
                    model,
                    item,
                    timeout=request_timeout,
                    max_retries=max_retries,
                )
                vllm_s = time.perf_counter() - started if stats is not None else 0
            lock_path = source + ".lock"
            waiting = time.perf_counter() if stats is not None else 0
            if Path(lock_path).exists():  # noqa: ASYNC240
                if codec is None:
                    await wait_for_lock_async(lock_path)
                else:
                    await wait_for_lock_async(lock_path, timeout=request_timeout)
            wait_s = time.perf_counter() - waiting if stats is not None else 0
            async with write_semaphore:
                started = time.perf_counter() if stats is not None else 0
                if legacy:
                    prefix = None
                    if (
                        codec is not None
                        or validate_outputs
                        or item.get("messages") is not None
                    ):
                        prefix, topk = await asyncio.to_thread(
                            _validated_payload,
                            source,
                            item,
                            validate_outputs,
                            legacy=True,
                            codec=codec,
                        )
                    # Keep the legacy cancellation boundary: a canceled validation
                    # must not proceed to publish or remove the server artifact.
                    await asyncio.to_thread(
                        publish_hidden_states, source, target, prefix, codec=codec
                    )
                else:
                    topk = await asyncio.to_thread(
                        validate_and_publish,
                        source,
                        target,
                        item,
                        validate_outputs,
                        codec=codec,
                    )
                write_s = time.perf_counter() - started if stats is not None else 0
        except _SpecZipError:
            cancel_event.set()
            raise
        except Exception as error:
            if fail_on_error:
                log.exception(
                    "Fatal: sample %d aborted with --fail-on-error: %s", idx, error
                )
                logging.shutdown()
                os._exit(1)
            log.warning("Skipping sample %d due to error: %s", idx, error)
            skipped_indices.append(idx)
            if stats is not None:
                stats["errors"] += 1
            if failure_tracker is not None and failure_tracker.record_failure():
                cancel_event.set()
                raise RuntimeError(
                    f"Aborting: {failure_tracker.threshold} consecutive samples "
                    "errored out. The vLLM server may be unreachable."
                ) from error
        else:
            if stats is not None:
                stats["ok"] += 1
                stats["total_vllm_s"] += vllm_s
                stats["total_wait_s"] += wait_s
                stats["total_write_s"] += write_s
                if topk is not None:
                    stats["tokens"] = stats.get("tokens", 0) + topk.tokens
                    stats["entries"] = stats.get("entries", 0) + topk.entries
                    stats["tail_mass"] = stats.get("tail_mass", 0.0) + topk.tail_mass
                log.debug(
                    "Sample %d: vLLM %.0f ms, lock wait %.0f ms, write %.0f ms",
                    idx,
                    vllm_s * 1000,
                    wait_s * 1000,
                    write_s * 1000,
                )
            if failure_tracker is not None:
                failure_tracker.record_success()
        finally:
            if stats is not None:
                _update_progress(pbar, stats)
            pbar.update(1)
            queue.task_done()


def _update_progress(pbar, stats):
    elapsed = time.perf_counter() - stats["start_time"]
    postfix = {"ok": stats["ok"], "err": stats["errors"]}
    if stats.get("tokens"):
        postfix["mean_k"] = f"{stats['entries'] / stats['tokens']:.1f}"
    if elapsed > 0 and stats["ok"] > 0:
        postfix["rps"] = f"{stats['ok'] / elapsed:.1f}"
        postfix["vllm"] = f"{stats['total_vllm_s'] / stats['ok'] * 1000:.0f}ms"
        postfix["wait"] = f"{stats['total_wait_s'] / stats['ok'] * 1000:.0f}ms"
        postfix["write"] = f"{stats['total_write_s'] / stats['ok'] * 1000:.0f}ms"
    pbar.set_postfix(postfix, refresh=False)


async def feed_queue(to_process, dataset, queue, cancel_event, *, legacy=False):
    for index in to_process:
        if cancel_event.is_set():
            break
        item = build_client_item(dataset[index], legacy_final_message=legacy)
        item = item | {"idx": index}
        while not cancel_event.is_set():
            try:
                queue.put_nowait(item)
                break
            except asyncio.QueueFull:
                await asyncio.sleep(0.1)


async def shutdown_workers(workers, queue, cancel_event, *, log=logger):
    """Stop workers and propagate the first non-cancellation exception."""
    log.info("Waiting for remaining file saves to complete...")
    # All consumers can reject a mismatched producer while the queue is full.
    # Don't block on a sentinel after the last consumer has exited.
    for _ in workers:
        while not cancel_event.is_set():
            try:
                queue.put_nowait(None)
                break
            except asyncio.QueueFull:
                await asyncio.sleep(0.05)
    if cancel_event.is_set():
        for task in workers:
            if not task.done():
                task.cancel()
    results = await asyncio.gather(*workers, return_exceptions=True)
    for result in results:
        if isinstance(result, Exception) and not isinstance(
            result, asyncio.CancelledError
        ):
            raise result


async def run_generation(args, dataset, *, legacy=False, log=logger):
    """Run either existing entrypoint's recipe over its already-loaded dataset."""
    validate_options(args)
    codec_path = getattr(args, "speczip_codec", None)
    if args.output is not None:
        directory = Path(args.output)
    elif codec_path is not None and Path(args.preprocessed_data).name in {
        "open_perfectblend_qwen3_4b_700k",
        "qwen3_4b_700k",
    }:
        directory = QWEN_4B_CACHE
    else:
        directory = Path(args.preprocessed_data) / "hidden_states"
    directory.mkdir(parents=True, exist_ok=True)
    existing = get_existing_hidden_state_indices(directory)
    codec = await asyncio.to_thread(_prepare_output, directory, existing, codec_path)
    num_samples = len(dataset)
    requested = range(0)
    if args.validate_outputs:
        requested = rank_indices(
            num_samples, args.max_samples, args.world_size, args.rank
        )
        local_existing = [index for index in existing if index in requested]
        valid = await asyncio.to_thread(
            validate_existing_hidden_states,
            directory,
            dataset,
            local_existing,
            codec=codec,
        )
        if len(valid) != len(local_existing):
            invalid = set(local_existing).difference(valid)
            existing = [index for index in existing if index not in invalid]
    if codec is not None and existing:
        await asyncio.to_thread(
            _check_remaining_ids, directory, codec, existing, requested
        )
    to_process = get_indices_to_process(
        num_samples, args.max_samples, existing, args.world_size, args.rank
    )
    if not to_process:
        return
    log.info(f"Processing {len(to_process)} samples")
    queue = asyncio.Queue(maxsize=args.concurrency * 4)
    vllm_semaphore = asyncio.Semaphore(args.concurrency)
    write_semaphore = asyncio.Semaphore(args.concurrency)
    skipped_indices = []
    cancel_event = asyncio.Event()
    stats = (
        None
        if legacy
        else {
            "ok": 0,
            "errors": 0,
            "total_vllm_s": 0.0,
            "total_wait_s": 0.0,
            "total_write_s": 0.0,
            "start_time": time.perf_counter(),
        }
    )
    threshold = args.max_consecutive_errors
    if threshold is None:
        threshold = args.concurrency
    tracker = None if args.fail_on_error else FailureTracker(threshold)
    async with openai.AsyncOpenAI(
        base_url=args.endpoint, api_key="EMPTY", max_retries=0
    ) as client:
        models = await client.models.list()
        if not legacy and not models.data:
            raise RuntimeError(
                "No models found on the vLLM server. "
                "Make sure the server is fully loaded."
            )
        model_id = models.data[0].id
        if args.model and args.model != model_id:
            raise ValueError(
                f"An explicit model name was passed ({args.model}) which doesn't match"
                f" found model_id {model_id}."
                "Please make sure --endpoint is set to the correct vllm instance."
            )
        with tqdm(total=len(to_process)) as pbar:
            workers = [
                asyncio.create_task(
                    worker(
                        client,
                        model_id,
                        queue,
                        pbar,
                        vllm_semaphore,
                        write_semaphore,
                        directory,
                        args.validate_outputs,
                        args.request_timeout,
                        args.max_retries,
                        args.fail_on_error,
                        skipped_indices,
                        cancel_event,
                        tracker,
                        stats,
                        legacy=legacy,
                        log=log,
                        codec=codec,
                    )
                )
                for _ in range(args.concurrency * 2)
            ]
            await feed_queue(to_process, dataset, queue, cancel_event, legacy=legacy)
            await shutdown_workers(workers, queue, cancel_event, log=log)
    if stats is not None and stats["ok"] > 0:
        elapsed = time.perf_counter() - stats["start_time"]
        log.info(
            "Timing: %.1fs elapsed, %.1f samples/s, "
            "avg vLLM request %.0f ms, avg lock wait %.0f ms, avg file write %.0f ms",
            elapsed,
            stats["ok"] / elapsed if elapsed > 0 else 0,
            stats["total_vllm_s"] / stats["ok"] * 1000,
            stats["total_wait_s"] / stats["ok"] * 1000,
            stats["total_write_s"] / stats["ok"] * 1000,
        )
    if stats and stats.get("tokens"):
        log.info(
            "Top-K teacher in new rows: mean_k=%.2f, mean_tail_mass=%.6g, "
            "%.1f bytes/token excluding file headers",
            stats["entries"] / stats["tokens"],
            stats["tail_mass"] / stats["tokens"],
            12 + 8 * (stats["entries"] + stats["ok"]) / stats["tokens"],
        )
    num_saved = len(to_process) - len(skipped_indices)
    log.info(f"Saved {num_saved} new data points to {directory}")
    if skipped_indices:
        log.warning(
            f"Skipped {len(skipped_indices)} samples due to errors: {skipped_indices}"
        )
