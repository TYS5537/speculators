"""Regenerate chat responses and publish their complete HS for offline training."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import sys
from pathlib import Path

import aiohttp
from filelock import FileLock
from tqdm import tqdm

from speculators.cli.regenerate_responses import load_input_dataset, prepare_row
from speculators.data_generation.complete_hs import collect_complete_hs
from speculators.data_generation.regeneration_helpers import (
    _post_chat,
    iter_regeneration_items,
    read_generation,
    regenerate_turns,
)
from speculators.data_generation.resampled_cache import ResampledCache

_LOG = logging.getLogger(__name__)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", default="open-perfectblend")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--endpoint", required=True, help="Local vLLM /v1 URL")
    parser.add_argument("--spool", type=Path, required=True)
    parser.add_argument("--provenance-dir", type=Path, required=True)
    parser.add_argument("--speczip-codec", type=Path)
    parser.add_argument("--target-layer-ids", nargs="+", type=int, required=True)
    parser.add_argument("--max-samples", type=int, help="Limit input conversations")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args(argv)
    for name in ("max_samples", "max_tokens", "concurrency", "timeout"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"{name} must be positive")
    args.endpoint = args.endpoint.rstrip("/")
    args.spool = args.spool.resolve(strict=True)
    args.output_dir = args.output_dir.resolve()
    if args.spool.is_relative_to(args.output_dir) or args.output_dir.is_relative_to(
        args.spool
    ):
        parser.error("Use separate paths for the server spool and output directory")
    return args


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(args) -> dict:
    model = Path(args.model).resolve()
    source = Path(args.dataset)
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    return {
        "dataset": args.dataset,
        "dataset_sha256": _digest(source) if source.is_file() else None,
        "model": str(model),
        "checkpoint": _digest(args.provenance_dir / "checkpoint_sha256.txt"),
        "model_files": {
            path.name: _digest(path)
            for path in (
                model / name
                for name in (
                    "config.json",
                    "generation_config.json",
                    "tokenizer_config.json",
                    "tokenizer.json",
                    "chat_template.jinja",
                )
            )
            if path.is_file()
        },
        "hidden_size": config["hidden_size"],
        "target_layer_ids": args.target_layer_ids,
        "max_tokens": args.max_tokens,
        "max_samples": args.max_samples,
    }


async def _conversation(args, cache, session, item, shape) -> int:
    key = item["primary_id"]
    samples = []

    async def post(payload):
        return await _post_chat(session, args.endpoint + "/chat/completions", payload)

    async def replay(ids):
        # A prompt-only transfer includes all original IDs. The prediction
        # made after the prompt is never used as a label.
        return await _post_chat(
            session,
            args.endpoint + "/completions",
            {
                "model": args.model,
                "prompt": ids,
                "add_special_tokens": False,
                "max_tokens": 1,
                "temperature": 0,
                "return_token_ids": True,
            },
        )

    async def stage(data, _prefix, index):
        (choice,) = data["choices"]
        reason = choice["finish_reason"]
        if reason not in ("stop", "length", "tool_calls"):
            raise ValueError(f"Unexpected finish reason for {key}: {reason}")
        # A token-only EOS response legitimately decodes to an empty string.
        ids, mask, assistant, calls = read_generation(
            data, index, allow_empty_text=True
        )
        path, replayed = await collect_complete_hs(
            data,
            ids,
            spool=args.spool,
            work=cache.root / ".work",
            codec=cache.codec,
            replay=replay,
            timeout=args.timeout,
            expected_shape=shape,
        )
        row = {
            "id": f"{key}_gen{index}",
            "primary_id": key,
            "input_ids": ids,
            "loss_mask": mask,
            "hs_path": path,
            "metadata": {"finish_reason": reason, "replayed": replayed},
        }
        return row, assistant, calls

    try:
        await regenerate_turns(
            post,
            item,
            model=args.model,
            max_tokens=args.max_tokens,
            sampling_params={
                "kv_transfer_params": {
                    "include_output_tokens": True,
                    "speculators_complete_hs": True,
                }
            },
            samples=samples,
            format_sample=stage,
        )
        cache.commit(item["idx"], key, samples)
    except (Exception, asyncio.CancelledError):
        for sample in samples:
            await asyncio.to_thread(Path(sample["hs_path"]).unlink, missing_ok=True)
        raise
    return sum(sample["metadata"]["replayed"] for sample in samples)


async def _generate(args, cache, shape, progress) -> int:
    config, rows, _ = load_input_dataset(args.dataset, None, None)
    stats = {"errors": 0, "conversations": 0, "replayed": 0}
    items = iter_regeneration_items(
        rows,
        config,
        prepare_row=prepare_row,
        seen_ids=set(),
        language_filter=None,
        limit=args.max_samples,
        error_file=sys.stderr,
        endpoint=args.endpoint,
        logger=_LOG,
        stats=stats,
        progress=progress,
    )
    # Serialize advancement of the streaming dataset, keeping at most one
    # conversation per worker resident while requests and disk IO overlap.
    lock = asyncio.Lock()

    async def worker(session):
        while True:
            async with lock:
                item = await asyncio.to_thread(next, items, None)
            if item is None:
                return
            if not cache.contains(item["idx"], item["primary_id"]):
                replays = await _conversation(args, cache, session, item, shape)
                stats["replayed"] += replays
            stats["conversations"] += 1
            progress.update(1)
            progress.set_postfix(replays=stats["replayed"], refresh=False)

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=args.timeout),
        connector=aiohttp.TCPConnector(limit=args.concurrency),
    ) as session:
        workers = [
            asyncio.create_task(worker(session)) for _ in range(args.concurrency)
        ]
        try:
            await asyncio.gather(*workers)
        finally:
            for task in workers:
                task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
    if stats["errors"]:
        raise ValueError("Invalid tool schemas in source data, refusing to publish")
    return stats["conversations"]


def main(argv=None):
    args = parse_args(argv)
    root = args.output_dir
    root.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root) + ".lock", timeout=0):
        identity = _identity(args)
        shape = (len(args.target_layer_ids) + 1, identity["hidden_size"])
        cache = ResampledCache(root, identity=identity, codec_path=args.speczip_codec)
        if cache.codec is not None and cache.codec.layout != shape:
            raise ValueError(f"Expected codec layout {shape}, got {cache.codec.layout}")
        count = None
        if not (root / "ready.json").exists():
            with tqdm(total=args.max_samples, unit="conversation") as progress:
                count = asyncio.run(_generate(args, cache, shape, progress))
        rows = cache.finish(expected_conversations=count)
        print(f"Ready for offline training: {rows} rows in {root}")


if __name__ == "__main__":
    main()
