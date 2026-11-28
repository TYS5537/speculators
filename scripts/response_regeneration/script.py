#!/usr/bin/env python3
import argparse
import asyncio
import json
import logging
import os
import sys
import time
from typing import Any

import aiohttp
from datasets import load_dataset
from tqdm import tqdm

from speculators.data_generation.configs import DATASET_CONFIGS, DatasetConfig
from speculators.data_generation.regeneration_helpers import (  # noqa: F401
    _TOOL_RESPONSE_RE,
    RETRYABLE_HTTP_STATUSES,
    SERVER_ERROR_STATUS,
    TurnResults,
    _chat_completion_payload,
    _content_hash,
    _is_present,
    _list_field,
    _maybe_json,
    _post_chat,
    _primary_identifier,
    build_boundary_sample,
    detect_server_model,
    extract_tools,
    extract_turn_results,
    iter_regeneration_items,
    load_seen,
    log_regeneration_summary,
    next_cached_tool_result,
    prepare_regeneration_row,
    process_regeneration_queue,
    read_generation,
    regenerate_turns,
    sanitize_filename,
)
from speculators.data_generation.vllm_client import (  # noqa: F401
    DEFAULT_MAX_RETRIES,
    InvalidResponseError,
    with_retries,
)

logger = logging.getLogger(__name__)

# On-policy regeneration has no multimodal support yet; off-policy `prepare-data`
# does, so these presets are gated here rather than dropped from the registry.
MULTIMODAL_DATASETS = {"sharegpt4v_coco"}
REGEN_DATASETS = [name for name in DATASET_CONFIGS if name not in MULTIMODAL_DATASETS]


def _dataset_choice(name: str) -> str:
    """Reject multimodal presets with a reason, not a bare invalid choice."""
    if name in MULTIMODAL_DATASETS:
        raise argparse.ArgumentTypeError(
            f"{name!r} is multimodal; on-policy regeneration does not support "
            "images yet. Use it off-policy with `prepare-data`."
        )
    return name


# ---------------------------------------------------------------------------
# CLI & run configuration
# ---------------------------------------------------------------------------


def parse_args():
    """Parse command-line arguments for the script."""
    parser = argparse.ArgumentParser(
        description="Regenerate dataset responses via a vLLM Chat API endpoint."
    )
    parser.add_argument(
        "--endpoint",
        default="http://127.0.0.1:8000/v1/chat/completions",
        help="vLLM OpenAI-compatible Chat Completions endpoint",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name exposed by vLLM (auto-detected if not specified)",
    )
    parser.add_argument(
        "--dataset",
        default="ultrachat",
        type=_dataset_choice,
        choices=REGEN_DATASETS,
        help="Dataset to process",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="Dataset split (defaults to dataset-specific split)",
    )
    parser.add_argument(
        "--subset",
        default=None,
        help=(
            "Dataset subset/config name "
            "(auto-detected from dataset config if not specified)"
        ),
    )
    parser.add_argument("--limit", type=int, default=None, help="Stop after N rows")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=64,
        help="Max concurrent requests",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="max_tokens for generation",
    )
    parser.add_argument(
        "--sampling-params",
        default=None,
        help=(
            "JSON object merged into each chat-completion request, "
            'e.g. \'{"temperature": 0.6, "top_p": 0.95, "seed": 0}\''
        ),
    )
    thinking_group = parser.add_mutually_exclusive_group()
    thinking_group.add_argument(
        "--enable-thinking",
        dest="enable_thinking",
        action="store_true",
        help="Generate target responses with thinking enabled.",
    )
    thinking_group.add_argument(
        "--disable-thinking",
        dest="enable_thinking",
        action="store_false",
        help="Generate target responses in non-thinking mode.",
    )
    parser.set_defaults(enable_thinking=None)
    parser.add_argument(
        "--outfile",
        default=None,
        help="Output JSONL path (auto-generated if not specified)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip rows already in outfile (by stable primary id)",
    )
    parser.add_argument(
        "--language-filter",
        default=None,
        help="Only process rows where language==this (e.g., EN)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=(
            "Max retry attempts per request on transient failure "
            f"(default: {DEFAULT_MAX_RETRIES})"
        ),
    )
    args = parser.parse_args()
    if args.max_retries < 0:
        parser.error("--max-retries must be >= 0")
    try:
        args.sampling_params = (
            json.loads(args.sampling_params) if args.sampling_params else {}
        )
    except json.JSONDecodeError as e:
        parser.error(f"--sampling-params is not valid JSON: {e}")
    if not isinstance(args.sampling_params, dict):
        parser.error("--sampling-params must be a JSON object")
    return args


# ---------------------------------------------------------------------------
# Row ingestion: user/system turns, tool schema, cached tool results
# ---------------------------------------------------------------------------


def _conversation_messages(row: dict[str, Any]) -> list:
    """The ``messages`` or ``conversations`` list from a row, else []."""
    convs = row.get("messages")
    if not (isinstance(convs, list) and convs):
        convs = row.get("conversations")
    return convs if isinstance(convs, list) else []


def extract_conversation(
    row: dict[str, Any], prompt_field: str | None
) -> tuple[list[dict[str, Any]], TurnResults]:
    """Read user/system turns and their source-matched tool results."""
    turns, results = extract_turn_results(_conversation_messages(row))
    if any(turn["role"] == "user" for turn in turns):
        return turns, results

    # no usable user turn: fall back to the prompt_field
    prompt = row.get(prompt_field) if prompt_field else None
    if prompt:
        return [{"role": "user", "content": prompt}], {}
    return [], {}


def prepare_row(
    row: dict[str, Any], config: DatasetConfig
) -> tuple[dict[str, Any], list[dict[str, Any]], TurnResults] | None:
    return prepare_regeneration_row(row, config, extract_conversation)


# ---------------------------------------------------------------------------
# Resume state & vLLM server IO
# ---------------------------------------------------------------------------


async def detect_model(endpoint: str) -> str:
    return await detect_server_model(endpoint, print)


# ---------------------------------------------------------------------------
# Regeneration: model response -> boundary training samples
# ---------------------------------------------------------------------------


def _sample_from_response(
    data: dict[str, Any],
    *,
    prefix: list[dict[str, Any]],
    conv_id: str,
    sample_index: int,
    idx: int,
    endpoint: str,
    sampling_params: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list | None]:
    input_ids, loss_mask, assistant_msg, tool_calls = read_generation(
        data, sample_index
    )
    sample = {
        "id": f"{conv_id}_gen{sample_index}",
        # Conversation-level key for --resume; the row `id` is generation-suffixed
        # and would never match a recomputed one.
        "primary_id": conv_id,
        "input_ids": input_ids,
        "loss_mask": loss_mask,
        # Review-only twin of input_ids; ignored by training.
        "conversations": [*prefix, assistant_msg],
        "metadata": {
            "idx": idx,
            "finish_reason": data["choices"][0].get("finish_reason"),
            "is_tool_call": bool(tool_calls),
            "usage": data.get("usage") or {},
            "endpoint": endpoint,
            "sampling_params": sampling_params,
        },
    }
    return sample, assistant_msg, tool_calls


def _regeneration_sampling_params(
    sampling_params: dict[str, Any], enable_thinking: bool | None
) -> dict[str, Any]:
    """Copy request options and apply thinking overrides without changing inputs."""
    effective_sampling_params = dict(sampling_params)
    if enable_thinking is not None:
        raw_chat_template_kwargs = effective_sampling_params.get("chat_template_kwargs")
        if raw_chat_template_kwargs is not None and not isinstance(
            raw_chat_template_kwargs, dict
        ):
            raise ValueError("chat_template_kwargs must be a JSON object")
        chat_template_kwargs = dict(raw_chat_template_kwargs or {})
        chat_template_kwargs["enable_thinking"] = enable_thinking
        effective_sampling_params["chat_template_kwargs"] = chat_template_kwargs
    return effective_sampling_params


async def regenerate_conversation(
    post_fn,
    item: dict[str, Any],
    *,
    model: str,
    max_tokens: int,
    endpoint: str,
    sampling_params: dict[str, Any],
    samples: list[dict[str, Any]],
    enable_thinking: bool | None = None,
) -> bool:
    """Regenerate a conversation and append one boundary sample per generation."""
    recorded_params = _regeneration_sampling_params(sampling_params, enable_thinking)

    def format_sample(data, prefix, sample_index):
        return _sample_from_response(
            data,
            prefix=prefix,
            conv_id=item["primary_id"],
            sample_index=sample_index,
            idx=item["idx"],
            endpoint=endpoint,
            sampling_params=recorded_params,
        )

    return await regenerate_turns(
        post_fn,
        item,
        model=model,
        max_tokens=max_tokens,
        samples=samples,
        sampling_params=recorded_params,
        format_sample=format_sample,
    )


def _log_summary(stats: dict[str, Any]) -> None:
    log_regeneration_summary(stats, time.perf_counter() - stats["start_time"], print)


# ---------------------------------------------------------------------------
# Worker pool & orchestration
# ---------------------------------------------------------------------------


async def worker(
    session: aiohttp.ClientSession,
    queue: "asyncio.Queue[dict[str, Any]]",
    args,
    out_fh,
    err_fh,
    endpoint: str,
    progress,
    stats: dict[str, Any],
):
    """Pull conversations off the queue and regenerate them into boundary rows.

    Each target generation becomes one boundary sample; tool calls reuse the
    source data's cached results (see ``regenerate_conversation``). Truncated
    conversations still emit the rows completed before the cut.
    """

    async def post(payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        result = await _post_chat(
            session, endpoint, payload, max_retries=args.max_retries
        )
        latency = time.perf_counter() - t0
        stats["total_request_s"] += latency
        stats["requests"] += 1
        logger.debug("vLLM request completed in %.0f ms", latency * 1000)
        return result

    async def generate(item, samples):
        return await regenerate_conversation(
            post,
            item,
            model=args.model,
            max_tokens=args.max_tokens,
            endpoint=endpoint,
            sampling_params=args.sampling_params,
            samples=samples,
            enable_thinking=getattr(args, "enable_thinking", None),
        )

    await process_regeneration_queue(
        queue,
        generate,
        out_fh=out_fh,
        err_fh=err_fh,
        endpoint=endpoint,
        progress=progress,
        stats=stats,
        clock=time.perf_counter,
    )


async def main():
    """Main async function to process dataset through vLLM endpoints."""
    args = parse_args()

    endpoint = args.endpoint
    print(f"Using endpoint: {endpoint}")

    # Auto-detect model if not specified
    if args.model is None:
        args.model = await detect_model(endpoint)

    print(f"Using model: {args.model}")

    # Get dataset configuration
    dataset_config = DATASET_CONFIGS[args.dataset]
    dataset_id = dataset_config.hf_path

    # Use dataset-specific defaults if not provided
    split = args.split if args.split is not None else dataset_config.split
    subset = args.subset if args.subset is not None else dataset_config.subset

    # Generate output filename if not specified
    if args.outfile is None:
        # Extract simple model name from full path
        model_name = args.model.split("/")[-1] if "/" in args.model else args.model
        model_name = sanitize_filename(model_name)
        args.outfile = f"{args.dataset}_{model_name}.jsonl"

    # Failed / partial conversations are written here instead of the training file.
    base, ext = os.path.splitext(args.outfile)
    error_outfile = f"{base}.errors{ext or '.jsonl'}"

    print(f"Using dataset: {dataset_id}")
    print(f"Split: {split}")
    print(f"Prompt field: {dataset_config.prompt_field}")
    print(f"Output file: {args.outfile}")
    print(f"Error file: {error_outfile}")
    print()

    seen_ids = load_seen(args.outfile) if args.resume else set()
    dataset = load_dataset(dataset_id, name=subset, split=split, streaming=True)

    queue: asyncio.Queue = asyncio.Queue(maxsize=args.concurrency * 4)

    timeout = aiohttp.ClientTimeout(total=None, sock_connect=90, sock_read=None)
    connector = aiohttp.TCPConnector(
        limit=None, force_close=False, enable_cleanup_closed=True
    )
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
    }

    async with aiohttp.ClientSession(
        timeout=timeout, connector=connector, headers=headers
    ) as session:
        with (
            open(args.outfile, "a", encoding="utf-8") as output_file,  # noqa: ASYNC230
            open(error_outfile, "a", encoding="utf-8") as error_file,  # noqa: ASYNC230
            tqdm(
                total=args.limit,
                desc="Generating responses",
                unit="sample",
                dynamic_ncols=True,
            ) as progress,
        ):
            stats = {
                "ok": 0,
                "errors": 0,
                "truncated": 0,
                "requests": 0,
                "completion_tokens": 0,
                "total_request_s": 0.0,
                "start_time": time.perf_counter(),
            }
            workers = [
                asyncio.create_task(
                    worker(
                        session,
                        queue,
                        args,
                        output_file,
                        error_file,
                        endpoint,
                        progress,
                        stats,
                    )
                )
                for _ in range(args.concurrency)
            ]

            items = iter_regeneration_items(
                dataset,
                dataset_config,
                prepare_row=prepare_row,
                seen_ids=seen_ids,
                language_filter=args.language_filter,
                limit=args.limit,
                error_file=error_file,
                endpoint=endpoint,
                logger=logger,
                stats=stats,
                progress=progress,
            )

            for queue_item in items:
                await queue.put(queue_item)

            # Signal workers to stop
            for _ in range(len(workers)):
                await queue.put(None)
            await asyncio.gather(*workers)

            _log_summary(stats)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(130)
