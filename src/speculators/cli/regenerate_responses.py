"""Regenerate-responses command — on-policy response regeneration via vLLM."""

import asyncio
import json
import logging
import random
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, cast

import aiohttp
import typer
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

from speculators.data_generation.configs import DATASET_CONFIGS, DatasetConfig
from speculators.data_generation.regeneration_helpers import (  # noqa: F401
    _TOOL_RESPONSE_RE,
    RETRYABLE_HTTP_STATUSES,
    SERVER_ERROR_STATUS,
    TurnResults,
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


# ---------------------------------------------------------------------------
# Row ingestion: user/system turns, tool schema, cached tool results
# ---------------------------------------------------------------------------


def _conversation_messages(row: dict[str, Any]) -> list:
    """The ``messages``, ``conversations``, or message-list ``prompt``, else []."""
    convs = row.get("messages")
    if not (isinstance(convs, list) and convs):
        convs = row.get("conversations")
    if not (isinstance(convs, list) and convs):
        convs = row.get("prompt")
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
    if isinstance(prompt, str) and prompt:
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


def _sample_from_response(
    data: dict[str, Any],
    *,
    detokenize: Callable[[list[int]], str],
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
        # Review-only decode of input_ids; ignored by training. Faithful to the
        # tokens by construction -- system/user context, the template's <think>
        # priming, and history with prior-turn reasoning already stripped.
        "text": detokenize(input_ids),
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

    def format_sample(data, _prefix, sample_index):
        return _sample_from_response(
            data,
            detokenize=detokenize,
            conv_id=item["primary_id"],
            sample_index=sample_index,
            idx=item["idx"],
            endpoint=endpoint,
            sampling_params=dict(recorded_params),
        )

    return await regenerate_turns(
        post_fn,
        item,
        model=model,
        max_tokens=max_tokens,
        samples=samples,
        sampling_params=recorded_params,
        format_sample=format_sample,
        max_context_tokens=max_tokens,
    )


def _log_summary(stats: dict[str, Any]) -> None:
    log_regeneration_summary(
        stats, time.perf_counter() - stats["start_time"], typer.echo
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
    """Pull conversations off the queue and regenerate them into boundary rows.

    Each target generation becomes one boundary sample; tool calls reuse the
    source data's cached results (see ``regenerate_conversation``). Truncated
    conversations still emit the rows completed before the cut.
    """

    async def post(payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        result = await _post_chat(session, endpoint, payload, max_retries=max_retries)
        latency = time.perf_counter() - t0
        stats["total_request_s"] += latency
        stats["requests"] += 1
        logger.debug("vLLM request completed in %.0f ms", latency * 1000)
        return result

    async def generate(item, samples):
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
        queue,
        generate,
        out_fh=out_fh,
        err_fh=err_fh,
        endpoint=endpoint,
        progress=progress,
        stats=stats,
        clock=time.perf_counter,
    )


def load_input_dataset(
    dataset_name: str, split: str | None, subset: str | None
) -> tuple[DatasetConfig, Any, str]:
    """Load either a registered Hugging Face preset or a local JSON/JSONL file."""
    if dataset_name not in REGEN_DATASETS:
        config = DatasetConfig(
            name=Path(dataset_name).stem,
            hf_path=dataset_name,
            split="train",
            prompt_field="prompt",
        )
        dataset = load_dataset(
            "json", data_files=config.hf_path, split=config.split, streaming=True
        )
        return config, dataset, config.split

    config = DATASET_CONFIGS[dataset_name]
    resolved_split = split if split is not None else config.split
    resolved_subset = subset if subset is not None else config.subset
    dataset = load_dataset(
        config.hf_path, name=resolved_subset, split=resolved_split, streaming=True
    )
    return config, dataset, resolved_split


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
    dataset_id = dataset_config.hf_path

    # Generate output filename if not specified
    if outfile is None:
        # Extract simple model name from full path
        model_short = model.split("/")[-1] if "/" in model else model
        model_short = sanitize_filename(model_short)
        source_name = sanitize_filename(dataset_config.name)
        outfile = f"{source_name}_{model_short}.jsonl"

    # Failed / partial conversations are written here instead of the training file.
    outpath = Path(outfile)
    suffix = outpath.suffix or ".jsonl"
    error_outfile = str(outpath.with_name(f"{outpath.stem}.errors{suffix}"))

    typer.echo(f"Using dataset: {dataset_id}")
    typer.echo(f"Split: {split}")
    typer.echo(f"Prompt field: {dataset_config.prompt_field}")
    typer.echo(f"Output file: {outfile}")
    typer.echo(f"Error file: {error_outfile}")
    typer.echo()

    seen_ids = load_seen(outfile) if resume else set()

    queue: asyncio.Queue = asyncio.Queue(maxsize=concurrency * 4)

    ensure_parent_dirs(outfile, error_outfile)

    timeout = aiohttp.ClientTimeout(total=None, sock_connect=90, sock_read=None)
    connector = aiohttp.TCPConnector(
        limit=0, force_close=False, enable_cleanup_closed=True
    )
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
    }

    async with aiohttp.ClientSession(
        timeout=timeout, connector=connector, headers=headers
    ) as session:
        with (
            Path(outfile).open("a", encoding="utf-8") as output_file,  # noqa: ASYNC230
            Path(error_outfile).open("a", encoding="utf-8") as error_file,  # noqa: ASYNC230
            tqdm(
                total=limit,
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
                    _worker(
                        session,
                        queue,
                        model=model,
                        max_tokens=max_tokens,
                        endpoint=endpoint,
                        sampling_params=sampling_params,
                        max_retries=max_retries,
                        out_fh=output_file,
                        err_fh=error_file,
                        progress=progress,
                        stats=stats,
                        detokenize=detokenize,
                    )
                )
                for _ in range(concurrency)
            ]

            rng = random.Random(seed)

            items = iter_regeneration_items(
                hf_dataset,
                dataset_config,
                prepare_row=prepare_row,
                seen_ids=seen_ids,
                language_filter=language_filter,
                limit=limit,
                error_file=error_file,
                endpoint=endpoint,
                logger=logger,
                stats=stats,
                progress=progress,
            )

            for queue_item in items:
                if reasoning_effort_dist is not None:
                    vals = list(reasoning_effort_dist)
                    queue_item["reasoning_effort"] = rng.choices(
                        vals, weights=list(reasoning_effort_dist.values())
                    )[0]
                if temperature_dist is not None:
                    queue_item["temperature"] = float(
                        rng.choices(
                            list(temperature_dist),
                            weights=list(temperature_dist.values()),
                        )[0]
                    )
                await queue.put(queue_item)

            # Signal workers to stop
            for _ in range(len(workers)):
                await queue.put(None)
            await asyncio.gather(*workers)

            _log_summary(stats)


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
