"""Consume vLLM spool files without shortening a resampled training example."""

from __future__ import annotations

import asyncio
import re
import stat
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import torch
from hs_connectors.cache_io import publish_packed
from safetensors import SafetensorError
from safetensors.torch import load_file

from speculators.data_generation.offline import check_hidden_states
from speculators.data_generation.vllm_client import wait_for_lock_async

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from hs_connectors.speczip import SpecZipCodec


def _require_regular(path: Path) -> None:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"Unsafe hidden-state file or lock: {path}")


def _spool_paths(response: dict, spool: Path) -> tuple[Path, Path | None]:
    transfer = (
        response.get("kv_transfer_params") if isinstance(response, dict) else None
    )
    handle = transfer.get("hidden_states_path") if isinstance(transfer, dict) else None
    if not isinstance(handle, str) or not handle:
        raise ValueError(
            "vLLM response is missing kv_transfer_params.hidden_states_path"
        )
    source = Path(handle)
    if (
        source.suffix != ".safetensors"
        or source.name.startswith(".")
        or re.fullmatch(r"speczip|hs_[0-9]+", source.stem, re.IGNORECASE)
        or ".." in source.parts
        or source.parent.resolve() != spool.resolve(strict=True)
        or source.is_symlink()
    ):
        raise ValueError(f"Unsafe hidden-state path for spool {spool}: {source}")
    lock = Path(f"{source}.lock")
    try:
        _require_regular(lock)
    except FileNotFoundError:
        return source, None
    return source, lock


def _validate(
    source: Path,
    input_ids: list[int],
    codec: SpecZipCodec | None,
    expected_shape: tuple[int, int] | None,
    *,
    allow_missing_last: bool,
) -> bool:
    try:
        sample = load_file(source)
    except SafetensorError as exc:
        raise ValueError(f"Invalid hidden-state safetensors file: {source}") from exc
    ids = sample.get("token_ids")
    if ids is None or ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected one-dimensional int32 or int64 token_ids")
    complete = len(ids) == len(input_ids)
    if not complete and not (allow_missing_last and 0 < len(ids) == len(input_ids) - 1):
        raise ValueError(
            f"Expected {len(input_ids)} hidden-state tokens, got {len(ids)}"
        )
    tokens = input_ids if complete else input_ids[:-1]
    if codec is None:
        if (
            sample.keys() != {"token_ids", "hidden_states"}
            or sample["hidden_states"].dtype != torch.bfloat16
        ):
            raise ValueError("Expected raw BF16 hidden states and token_ids")
        check_hidden_states(sample, tokens)
        shape = tuple(sample["hidden_states"].shape[1:])
    else:
        codec.prepare_for_cache(sample, tokens)
        shape = codec.layout
    if expected_shape is not None and shape != expected_shape:
        raise ValueError(f"Expected hidden-state shape {expected_shape}, got {shape}")
    return complete


def _consume(
    source: Path,
    work: Path,
    input_ids: list[int],
    codec: SpecZipCodec | None,
    expected_shape: tuple[int, int] | None,
    replay_response: dict | None,
) -> str | None:
    _require_regular(source)
    # Claim the finished response before validation. Cleanup can never unlink a
    # later response that reuses the same request ID.
    key = uuid4().hex
    claimed = source.rename(source.with_name(f".{key}.tmp"))
    try:
        if replay_response is not None:
            choices = replay_response.get("choices")
            if choices and choices[0].get("prompt_token_ids", input_ids) != input_ids:
                raise ValueError("Replay prompt_token_ids do not match input_ids")
        if not _validate(
            claimed,
            input_ids,
            codec,
            expected_shape,
            allow_missing_last=replay_response is None,
        ):
            return None
        target = work / f"{key}.safetensors"
        publish_packed(claimed, target)
        claimed = None  # publish_packed consumes its source.
        return str(target)
    finally:
        if claimed is not None:
            claimed.unlink(missing_ok=True)


async def _stage(operation: Awaitable[str | None]) -> str | None:
    # A worker thread can outlive cancellation. Join it before returning control
    # to the caller so a late publication cannot leave an unreferenced file.
    task = asyncio.ensure_future(operation)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        (result,) = await asyncio.gather(task, return_exceptions=True)
        if isinstance(result, str):
            await asyncio.to_thread(Path(result).unlink, missing_ok=True)
        raise


async def collect_complete_hs(
    response: dict,
    input_ids: list[int],
    *,
    spool: Path,
    work: Path,
    codec: SpecZipCodec | None,
    replay: Callable[[list[int]], Awaitable[dict]],
    timeout: float,
    expected_shape: tuple[int, int] | None = None,
) -> tuple[str, bool]:
    """Stage a full response, replaying once if decode omitted the final token.

    The run creates the shared work directory once, before starting workers.
    A replay must supply every prompt row. Never splice rows across requests,
    crop the sample, or decode and re-encode an already packed response.
    """
    if not input_ids:
        raise ValueError("Expected nonempty input_ids")
    for used_replay in (False, True):
        if used_replay:
            response = await asyncio.wait_for(replay(input_ids), timeout=timeout)
        source, lock = await asyncio.to_thread(_spool_paths, response, spool)
        if lock is not None:
            # On timeout the producer may still be writing. Leave both files alone.
            await wait_for_lock_async(str(lock), timeout=timeout)
        result = await _stage(
            asyncio.to_thread(
                _consume,
                source,
                work,
                input_ids,
                codec,
                expected_shape,
                response if used_replay else None,
            )
        )
        if result is not None:
            return result, used_replay
    raise ValueError("Replay did not produce complete hidden states")
