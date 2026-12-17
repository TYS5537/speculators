#!/usr/bin/env python3
import argparse
import asyncio
import json
import logging
import os
import sys
import time
from functools import partial
from typing import Any

import aiohttp

from speculators.data_generation import regeneration_helpers as shared
from speculators.data_generation.regeneration_helpers import (  # noqa: F401
    MULTIMODAL_DATASETS,
    REGEN_DATASETS,
    _post_chat,
    _primary_identifier,
    _sample_from_response,
    build_boundary_sample,
    detect_server_model,
    extract_tools,
    load_input_dataset,
    load_seen,
    process_regeneration_queue,
    regenerate_turns,
    run_jsonl_regeneration,
    sanitize_filename,
)
from speculators.data_generation.vllm_client import DEFAULT_MAX_RETRIES

logger = logging.getLogger(__name__)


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


# The original script accepts list-valued bare prompts as a single user message.
extract_conversation = partial(shared.extract_conversation, legacy_prompt=True)
prepare_row = partial(shared.prepare_row, legacy_prompt=True)


async def detect_model(endpoint: str) -> str:
    return await detect_server_model(endpoint, print)


# ---------------------------------------------------------------------------
# Regeneration: model response -> boundary training samples
# ---------------------------------------------------------------------------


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

    return await regenerate_turns(
        post_fn,
        item,
        model=model,
        max_tokens=max_tokens,
        samples=samples,
        sampling_params=recorded_params,
        format_sample=partial(
            _sample_from_response,
            conv_id=item["primary_id"],
            idx=item["idx"],
            endpoint=endpoint,
            sampling_params=recorded_params,
        ),
    )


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
    async def generate(post, item, samples):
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
        session,
        queue,
        generate,
        post_chat=_post_chat,
        max_retries=args.max_retries,
        logger=logger,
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

    config, dataset, split = load_input_dataset(args.dataset, args.split, args.subset)

    # Generate output filename if not specified
    if args.outfile is None:
        model_name = sanitize_filename(args.model.rsplit("/", 1)[-1])
        args.outfile = f"{args.dataset}_{model_name}.jsonl"

    # Failed / partial conversations are written here instead of the training file.
    base, ext = os.path.splitext(args.outfile)
    error_outfile = f"{base}.errors{ext or '.jsonl'}"

    await run_jsonl_regeneration(
        dataset,
        config,
        worker=partial(worker, args=args),
        prepare_row=prepare_row,
        outfile=args.outfile,
        error_outfile=error_outfile,
        endpoint=endpoint,
        split=split,
        concurrency=args.concurrency,
        limit=args.limit,
        resume=args.resume,
        language_filter=args.language_filter,
        logger=logger,
        emit=print,
    )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(130)
