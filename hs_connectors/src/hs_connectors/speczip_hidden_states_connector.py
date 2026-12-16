"""Asynchronous producer-side SpecZip for vLLM's extract_hidden_states method.

The scheduler and request locks follow ExampleHiddenStatesConnector. KV blocks
can be recycled after the gather event, while the per-file lock stays held
until the worker has encoded and atomically published the entire sample.
"""

from __future__ import annotations

import os
import threading
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector import (  # noqa: E501
    ExampleHiddenStatesConnector,
    extract_from_kv_cache,
)

from hs_connectors.cache_io import atomic_publish
from hs_connectors.speczip import SpecZipCodec
from hs_connectors.topk_projection import TopKProjector


def _projection_device(requested: str, source: torch.device) -> torch.device:
    if requested == "auto":
        return source if source.type in {"cuda", "npu"} else torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cpu":
        return device
    if device.index is None:
        if source.type == device.type:
            return source
        device = torch.device(
            device.type, torch.get_device_module(device).current_device()
        )
    return device


class SpecZipHiddenStatesConnector(ExampleHiddenStatesConnector):
    """Encode from a private gather buffer on TP rank zero, with bounded backlog."""

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        if not hasattr(super(), "_submit_async_write") or not hasattr(
            self, "_req_copy_events"
        ):
            raise RuntimeError(
                "SpecZip requires vLLM's asynchronous hidden-state writer hooks "
                "(e.g. vLLM 0.27.1)"
            )
        extra = self._kv_transfer_config.get_from_extra_config
        self._codec_path = extra("speczip_codec", None)
        self._teacher_model = extra("speczip_teacher_model", None)
        self._teacher_projector: TopKProjector | None = None
        self._requested_device = extra("speczip_device", "auto")
        depth = extra("speczip_queue_depth", 4)
        if not self._codec_path or depth < 1 or not self.use_lock:
            raise ValueError(
                "SpecZip requires a codec, positive queue depth and file locks"
            )
        self._capacity = threading.BoundedSemaphore(depth)
        self._streams = threading.local()
        self._codec: SpecZipCodec | None = None

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        super().register_kv_caches(kv_caches)
        if not self._is_tp_rank_zero:
            return
        cache = self._kv_cache
        codec = SpecZipCodec.load(self._codec_path)
        if cache.dtype != torch.bfloat16 or cache.shape[2:] != codec.layout:
            raise ValueError(
                f"SpecZip requires BF16 taps + teacher with layout {codec.layout}, "
                f"got {cache.dtype} {tuple(cache.shape[2:])}"
            )
        self._projection = _projection_device(self._requested_device, cache.device)
        self._copy_device = torch.get_device_module(cache.device)
        with self._source_device():
            self._copy_stream = self._copy_device.Stream()
        if codec.teacher_compression == "topk":
            if not self._teacher_model:
                raise ValueError("Top-K SpecZip requires speczip_teacher_model")
            projector = TopKProjector.from_pretrained(
                self._teacher_model, device=self._projection
            )
            if (
                projector.hidden_size != codec.layout[1]
                or projector.vocab_size != codec.teacher_vocab_size
            ):
                raise ValueError("Top-K verifier dimensions do not match SpecZip codec")
            self._teacher_projector = projector
        if self._projection.type != "cpu":
            module = torch.get_device_module(self._projection)
            with module.device(self._projection):
                codec.to(self._projection)
                # Writer streams share the immutable basis and optional teacher.
                module.current_stream().synchronize()
        self._codec = codec

    def _source_device(self):
        device = self._kv_cache.device
        if device.type == "cpu":
            return nullcontext()
        return self._copy_device.device(device)

    def _gather(self, pending: Any) -> tuple[torch.Tensor, Any]:
        """Take a private snapshot before vLLM reuses the request's KV slots."""
        cache = self._kv_cache
        tokens = len(pending.token_ids)
        blocks = torch.as_tensor(pending.block_ids, device="cpu", dtype=torch.long)
        offsets = torch.arange(self._block_size, device="cpu")
        slots = (blocks[:, None] * self._block_size + offsets).flatten()[:tokens]
        if slots.numel() != tokens:
            raise ValueError("Too few KV slots for SpecZip token IDs")
        module = self._copy_device
        stream = self._copy_stream
        with self._source_device():
            stream.wait_stream(module.current_stream())
        with self._source_device(), module.stream(stream):
            if cache.stride(0) == self._block_size * cache.stride(1):
                # Avoid device-side integer division on Ascend. A view is safe
                # here only when adjacent KV blocks have no padding.
                flat = cache.view(-1, *cache.shape[2:])
                slots = slots.to(cache.device, dtype=torch.int32, non_blocking=True)
                hs = flat.index_select(0, slots)
            else:
                slots = slots.to(cache.device, non_blocking=True)
                hs = extract_from_kv_cache(cache, slots, tokens)
            if cache.device != self._projection and cache.device.type != "cpu":
                # Explicit CPU or separate-device projection. No BF16 file.
                host = torch.empty_like(hs, device="cpu", pin_memory=True)
                host.copy_(hs, non_blocking=True)
                hs = host
            ready = module.Event()
            ready.record(stream)
        return hs, ready

    def _submit_async_write(self, pending: Any) -> None:
        if not self._is_tp_rank_zero:
            return
        req_id = pending.req_id
        if req_id in self._req_futures:
            raise RuntimeError(f"Duplicate SpecZip request {req_id}")
        # Reserve before allocating a gather buffer, not inside the writer.
        self._capacity.acquire()
        fd = self._lock_fds.pop(req_id, None)
        try:
            if fd is None:
                # vLLM normally acquires this in wait_for_save, before replying.
                fd = _acquire_lock(pending.filename)
            path = Path(pending.filename)
            if path.exists():
                raise FileExistsError(f"SpecZip response already exists: {path}")
            states, ready = self._gather(pending)
            sample = {"token_ids": pending.token_ids.clone(), "hidden_states": states}
            future = self._executor.submit(self._write_sample, sample, ready, path, fd)
        except BaseException:
            self._capacity.release()
            if fd is not None:
                os.close(fd)
            raise
        # Inherited get_finished() polls only the snapshot, never disk I/O.
        self._req_copy_events[req_id] = ready
        self._req_futures[req_id] = future
        future.add_done_callback(partial(self._on_write_done, req_id))

    def _encode(self, sample: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self._codec is None:
            raise RuntimeError("SpecZip writer was not initialized")
        if self._projection.type == "cpu":
            return self._codec.encode(sample, teacher_projector=self._teacher_projector)
        module = torch.get_device_module(self._projection)
        with module.device(self._projection):
            if not hasattr(self._streams, "encode"):
                self._streams.encode = module.Stream()
            stream = self._streams.encode
            with module.stream(stream):
                states = sample["hidden_states"]
                if states.device.type != "cpu":
                    states.record_stream(stream)
                return self._codec.encode(
                    sample, teacher_projector=self._teacher_projector
                )

    @torch.inference_mode()
    def _write_sample(
        self, sample: dict[str, torch.Tensor], ready: Any, path: Path, fd: int
    ) -> None:
        try:
            # A new pool thread may have no current Ascend device yet.
            with self._source_device():
                ready.synchronize()
            packed = self._encode(sample)
            with atomic_publish(path) as temporary:
                save_file(packed, str(temporary))
        finally:
            try:
                os.close(fd)
            finally:
                self._capacity.release()

    def shutdown(self) -> None:
        """Drain writes and release any locks for aborted requests."""
        self._executor.shutdown(wait=True)
        while self._lock_fds:
            _, fd = self._lock_fds.popitem()
            os.close(fd)
        super().shutdown()


def _acquire_lock(filename: str) -> int:
    import fcntl  # noqa: PLC0415

    path = Path(str(filename) + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
    except BaseException:
        os.close(fd)
        raise
    return fd
