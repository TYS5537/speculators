"""Regenerate-responses command — on-policy response regeneration via vLLM."""

import asyncio
import json
import logging
import random
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Annotated, Any, cast

import aiohttp
import typer
from transformers import AutoTokenizer

from speculators.data_generation.regeneration_helpers import (  # noqa: F401
    MULTIMODAL_DATASETS,
    REGEN_DATASETS,
    _post_chat,
    _primary_identifier,
    _sample_from_response,
    build_boundary_sample,
    detect_server_model,
    extract_conversation,
    extract_tools,
    load_input_dataset,
    load_seen,
    prepare_row,
    process_regeneration_queue,
    regenerate_turns,
    run_jsonl_regeneration,
    sanitize_filename,
)
from speculators.data_generation.vllm_client import DEFAULT_MAX_RETRIES

logger = logging.getLogger(__name__)


async def detect_model(endpoint: str) -> str:
    return await detect_server_model(endpoint, typer.echo)


def build_detokenizer(model: str) -> Callable[[list[int]], str]:
    """Return a decoder for the review-only ``text`` twin (see _sample_from_response).

    Loads ``model``'s tokenizer so the twin is exactly ``decode(input_ids)``;
    ``skip_special_tokens=False`` keeps the chat/control tokens (``<|im_start|>``,
    ``<think>``, ``<|im_end|>``) visible. Pass a tokenizer path as ``--model``
    (the checkpoint, not a ``--served-model-name`` alias).
    """
    typer.echo(f"Loading tokenizer: {model}")
    tokenizer = AutoTokenizer.from_pretrained(model)

    def detokenize(token_ids: list[int]) -> str:
        # decode() is typed str | list[str]; a 1-D id list always yields str.
        return cast("str", tokenizer.decode(token_ids, skip_special_tokens=False))

    return detokenize


# ---------------------------------------------------------------------------
# Regeneration: model response -> boundary training samples
# ---------------------------------------------------------------------------


async def regenerate_conversation(
    post_fn,
    item: dict[str, Any],
    *,
    model: str,
    max_tokens: int,
    endpoint: str,
    sampling_params: dict[str, Any],
    samples: list[dict[str, Any]],
    detokenize: Callable[[list[int]], str],
    reasoning_effort: str | None = None,
    temperature: float | None = None,
) -> bool:
    """Regenerate a conversation and append one boundary sample per generation."""
    recorded_params = dict(sampling_params)
    if reasoning_effort is not None:
        recorded_params["reasoning_effort"] = reasoning_effort
    if temperature is not None:
        recorded_params["temperature"] = temperature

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
            detokenize=detokenize,
        ),
        max_context_tokens=max_tokens,
    )


def ensure_parent_dirs(*paths: str) -> None:
    """Create parent directories for output files.

    open(..., "a") creates the file but not its parent directories.
    """
    for path in paths:
        parent = Path(path).parent
        if parent != Path():
            parent.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Worker pool & orchestration
# ---------------------------------------------------------------------------


async def _worker(
    session: aiohttp.ClientSession,
    queue: "asyncio.Queue[dict[str, Any]]",
    *,
    model: str,
    max_tokens: int,
    endpoint: str,
    sampling_params: dict[str, Any],
    max_retries: int,
    out_fh,
    err_fh,
    progress,
    stats: dict[str, Any],
    detokenize: Callable[[list[int]], str],
):
    async def generate(post, item, samples):
        truncated = await regenerate_conversation(
            post,
            item,
            model=model,
            max_tokens=max_tokens,
            endpoint=endpoint,
            sampling_params=sampling_params,
            samples=samples,
            detokenize=detokenize,
            reasoning_effort=item.get("reasoning_effort"),
            temperature=item.get("temperature"),
        )
        return truncated or any(
            sample.get("metadata", {}).get("finish_reason") == "length"
            for sample in samples
        )

    await process_regeneration_queue(
        session,
        queue,
        generate,
        post_chat=_post_chat,
        max_retries=max_retries,
        logger=logger,
        out_fh=out_fh,
        err_fh=err_fh,
        endpoint=endpoint,
        progress=progress,
        stats=stats,
        clock=time.perf_counter,
    )


async def _run(
    *,
    endpoint: str,
    model: str | None,
    dataset_name: str,
    split: str | None,
    subset: str | None,
    limit: int | None,
    concurrency: int,
    max_tokens: int,
    sampling_params: dict[str, Any],
    outfile: str | None,
    resume: bool,
    language_filter: str | None,
    max_retries: int,
    reasoning_effort_dist: dict[str, float] | None,
    temperature_dist: dict[str, float] | None,
    seed: int | None,
) -> None:
    """Main async function to process dataset through vLLM endpoints."""
    typer.echo(f"Using endpoint: {endpoint}")

    # Auto-detect model if not specified
    if model is None:
        model = await detect_model(endpoint)

    typer.echo(f"Using model: {model}")
    if reasoning_effort_dist:
        typer.echo(f"Reasoning effort distribution: {reasoning_effort_dist}")
    if temperature_dist:
        typer.echo(f"Temperature distribution: {temperature_dist}")
    if reasoning_effort_dist or temperature_dist:
        typer.echo(f"Sampling seed: {seed}")

    # Decoder for the review-only `text` twin; see build_detokenizer.
    detokenize = build_detokenizer(model)

    dataset_config, hf_dataset, split = load_input_dataset(dataset_name, split, subset)

    # Generate output filename if not specified
    if outfile is None:
        model_short = sanitize_filename(model.rsplit("/", 1)[-1])
        source_name = sanitize_filename(dataset_config.name)
        outfile = f"{source_name}_{model_short}.jsonl"

    # Failed / partial conversations are written here instead of the training file.
    outpath = Path(outfile)
    suffix = outpath.suffix or ".jsonl"
    error_outfile = str(outpath.with_name(f"{outpath.stem}.errors{suffix}"))

    ensure_parent_dirs(outfile, error_outfile)
    rng = random.Random(seed)

    def configure_item(item):
        if reasoning_effort_dist is not None:
            item["reasoning_effort"] = rng.choices(
                list(reasoning_effort_dist),
                weights=list(reasoning_effort_dist.values()),
            )[0]
        if temperature_dist is not None:
            item["temperature"] = float(
                rng.choices(
                    list(temperature_dist), weights=list(temperature_dist.values())
                )[0]
            )

    await run_jsonl_regeneration(
        hf_dataset,
        dataset_config,
        worker=partial(
            _worker,
            model=model,
            max_tokens=max_tokens,
            sampling_params=sampling_params,
            max_retries=max_retries,
            detokenize=detokenize,
        ),
        prepare_row=prepare_row,
        outfile=outfile,
        error_outfile=error_outfile,
        endpoint=endpoint,
        split=split,
        concurrency=concurrency,
        limit=limit,
        resume=resume,
        language_filter=language_filter,
        logger=logger,
        emit=typer.echo,
        configure_item=configure_item,
    )


def _validate_dataset(value: str) -> str:
    """Validate a registered preset or a local JSON/JSONL file."""
    if value in MULTIMODAL_DATASETS:
        raise typer.BadParameter(
            f"{value!r} is multimodal; on-policy regeneration does not support "
            "images yet. Use it off-policy with `prepare-data`."
        )
    if value in REGEN_DATASETS:
        return value

    dataset_path = Path(value)
    if dataset_path.suffix.lower() not in {".json", ".jsonl"}:
        raise typer.BadParameter(
            f"{value!r} is not a supported dataset preset or local .json/.jsonl file"
        )
    if not dataset_path.is_file():
        raise typer.BadParameter(f"dataset file does not exist: {value}")
    return str(dataset_path)


def regenerate_responses(
    endpoint: Annotated[
        str,
        typer.Option(
            help="vLLM OpenAI-compatible Chat Completions endpoint",
        ),
    ] = "http://127.0.0.1:8000/v1/chat/completions",
    model: Annotated[
        str | None,
        typer.Option(
            help="Model name exposed by vLLM (auto-detected if not specified)",
        ),
    ] = None,
    dataset: Annotated[
        str,
        typer.Option(
            help=(
                "Registered dataset preset or local .json/.jsonl file. "
                "Presets: " + ", ".join(REGEN_DATASETS)
            ),
            metavar="PRESET_OR_PATH",
            callback=_validate_dataset,
        ),
    ] = "ultrachat",
    split: Annotated[
        str | None,
        typer.Option(
            help="Dataset split (defaults to dataset-specific split)",
        ),
    ] = None,
    subset: Annotated[
        str | None,
        typer.Option(
            help=(
                "Dataset subset/config name "
                "(auto-detected from dataset config if not specified)"
            ),
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(help="Stop after N rows"),
    ] = None,
    concurrency: Annotated[
        int,
        typer.Option(help="Max concurrent requests"),
    ] = 64,
    max_tokens: Annotated[
        int,
        typer.Option(help="max_tokens for generation"),
    ] = 8192,
    sampling_params: Annotated[
        str | None,
        typer.Option(
            help=(
                "JSON object merged into each chat-completion request, "
                'e.g. \'{"temperature": 0.6, "top_p": 0.95, "seed": 0}\''
            ),
        ),
    ] = None,
    outfile: Annotated[
        str | None,
        typer.Option(
            help="Output JSONL path (auto-generated if not specified)",
        ),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option(
            "--resume",
            help="Skip rows already in outfile (by stable primary id)",
        ),
    ] = False,
    language_filter: Annotated[
        str | None,
        typer.Option(
            help="Only process rows where language==this (e.g., EN)",
        ),
    ] = None,
    max_retries: Annotated[
        int,
        typer.Option(
            help=(
                "Max retry attempts per request on transient failure "
                f"(default: {DEFAULT_MAX_RETRIES})"
            ),
        ),
    ] = DEFAULT_MAX_RETRIES,
    reasoning_effort: Annotated[
        str | None,
        typer.Option(
            help=(
                "Reasoning effort distribution as a JSON dict of "
                'level to weight, e.g. \'{"low": 0.2, "high": 0.2, "max": 0.6}\''
            ),
        ),
    ] = None,
    temperature: Annotated[
        str | None,
        typer.Option(
            help=(
                "Temperature distribution as a JSON dict of "
                'value to weight, e.g. \'{"0.6": 0.3, "1.0": 0.7}\''
            ),
        ),
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option(
            help=(
                "Seed for random selection of reasoning effort / temperature "
                "per conversation, for reproducible runs"
            ),
        ),
    ] = None,
) -> None:
    """Regenerate dataset responses via a vLLM Chat API endpoint.

    Connects to a running vLLM instance, regenerates assistant responses for a
    dataset's conversations on-policy, and writes boundary training samples
    (prompt + completion token ids with loss mask) to a JSONL file.
    """
    if dataset not in REGEN_DATASETS and (split is not None or subset is not None):
        raise typer.BadParameter("--split and --subset only apply to dataset presets")

    if max_retries < 0:
        raise typer.BadParameter("--max-retries must be >= 0")

    parsed_sampling_params: dict[str, Any] = {}
    if sampling_params is not None:
        try:
            parsed_sampling_params = json.loads(sampling_params)
        except json.JSONDecodeError as e:
            raise typer.BadParameter(f"--sampling-params is not valid JSON: {e}") from e
        if not isinstance(parsed_sampling_params, dict):
            raise typer.BadParameter("--sampling-params must be a JSON object")

    parsed_reasoning_effort = (
        json.loads(reasoning_effort) if reasoning_effort is not None else None
    )
    parsed_temperature = json.loads(temperature) if temperature is not None else None

    weight_tol = 1e-6
    for flag, dist in [
        ("--reasoning-effort", parsed_reasoning_effort),
        ("--temperature", parsed_temperature),
    ]:
        if dist is not None and abs(sum(dist.values()) - 1.0) > weight_tol:
            total = sum(dist.values())
            raise typer.BadParameter(f"{flag} weights must sum to 1.0, got {total}")

    try:
        asyncio.run(
            _run(
                endpoint=endpoint,
                model=model,
                dataset_name=dataset,
                split=split,
                subset=subset,
                limit=limit,
                concurrency=concurrency,
                max_tokens=max_tokens,
                sampling_params=parsed_sampling_params,
                outfile=outfile,
                resume=resume,
                language_filter=language_filter,
                max_retries=max_retries,
                reasoning_effort_dist=parsed_reasoning_effort,
                temperature_dist=parsed_temperature,
                seed=seed,
            )
        )
    except KeyboardInterrupt:
        sys.exit(130)
