"""Shared response-regeneration helpers; entry points keep their row policies."""

import hashlib
import inspect
import json
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import aiohttp

from speculators.data_generation.configs import DatasetConfig
from speculators.data_generation.vllm_client import InvalidResponseError, with_retries

_TOOL_RESPONSE_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
CachedResult = tuple[str, str, Any]  # source function name, canonical arguments, result
TurnResults = dict[int, list[CachedResult]]
SERVER_ERROR_STATUS = 500
RETRYABLE_HTTP_STATUSES = {408, 409, 425, 429}


def _message_role_content(m: dict) -> tuple[str | None, Any]:
    """Canonical ``(role, content)`` for a message across the role/content and
    from/value schemas. ``role`` collapses ``human`` to ``user``; ``system`` and
    ``tool`` pass through; anything else (assistant/gpt) returns ``None``."""
    role = m.get("role") or m.get("from")
    content = m.get("content")
    if content is None:
        content = m.get("value")
    if role in ("user", "human"):
        return "user", content
    if role in ("system", "tool"):
        return role, content
    return None, content


def _maybe_json(value: Any):
    """Best-effort JSON decode; return None if the value is not valid JSON."""
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return None


def _list_field(row, key) -> list | None:
    """Non-empty list from ``row[key]`` (JSON-decoded if a string), else None."""
    value = row.get(key)
    if isinstance(value, str):
        value = _maybe_json(value)
    return value if isinstance(value, list) and value else None


def extract_tools(row) -> list | None:
    """Return the OpenAI-style ``tools`` schema for a row, or ``None``.

    Reads the ``tools`` column -- a list, or a JSON-string encoding one, as the
    Hermes function-calling dataset stores it. A row that declares a ``tools``
    field we cannot read as a list raises ``ValueError`` rather than silently
    regenerating tool-free; a tool-free row returns ``None``.
    """
    tools = _list_field(row, "tools")
    if tools:
        return tools
    if row.get("tools") not in (None, "", [], {}):
        raise ValueError("a tools field is present but not a usable list")
    return None


def _call_signature(function: Any) -> tuple[str, str] | None:
    if not isinstance(function, dict):
        return None
    name = function.get("name")
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        arguments = _maybe_json(arguments)
    if not isinstance(name, str) or not name or not isinstance(arguments, dict):
        return None
    try:
        return name, json.dumps(arguments, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return None


def _source_call(assistant: Any) -> dict | None:
    if not isinstance(assistant, dict):
        return None
    if (assistant.get("role") or assistant.get("from")) not in ("assistant", "gpt"):
        return None
    calls = assistant.get("tool_calls")
    if calls is not None:
        if isinstance(calls, list) and len(calls) == 1 and isinstance(calls[0], dict):
            return calls[0]
        return None
    _, text = _message_role_content(assistant)
    blocks = _TOOL_CALL_RE.findall(text) if isinstance(text, str) else []
    return {"function": _maybe_json(blocks[0])} if len(blocks) == 1 else None


def _source_result(assistant: Any, reply: Any) -> CachedResult | None:
    call = _source_call(assistant)
    if call is None or not isinstance(reply, dict):
        return None
    role, content = _message_role_content(reply)
    if role != "tool" or content is None:
        return None
    signature = _call_signature(call.get("function"))
    call_id = call.get("id")
    if signature is None or reply.get("tool_call_id") not in (None, call_id):
        return None
    name, arguments = signature
    if reply.get("name") not in (None, name):
        return None
    if isinstance(content, str) and "<tool_response>" in content:
        blocks = _TOOL_RESPONSE_RE.findall(content)
        result = _maybe_json(blocks[0]) if len(blocks) == 1 else None
        if not isinstance(result, dict) or result.get("name") != name:
            return None
    return name, arguments, content


def extract_turn_results(messages: list) -> tuple[list[dict[str, Any]], TurnResults]:
    """Collect the contiguous source call/result chain following each user turn."""
    turns = []
    results: TurnResults = {}
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        role, content = _message_role_content(message)
        if role not in ("user", "system") or not content:
            continue
        turn_index = len(turns)
        turns.append({"role": role, "content": content})
        if role != "user":
            continue
        for pos in range(index + 1, len(messages) - 1, 2):
            result = _source_result(messages[pos], messages[pos + 1])
            if result is None:
                break
            if pos + 2 < len(messages):
                following = messages[pos + 2]
                if (
                    isinstance(following, dict)
                    and _message_role_content(following)[0] == "tool"
                ):
                    break  # multiple replies for a single call
            results.setdefault(turn_index, []).append(result)
    return turns, results


def next_cached_tool_result(
    calls: list, results: Iterator[CachedResult]
) -> dict[str, Any] | None:
    """Replay only a matching single call at this position within the source turn."""
    result = next(results, None)
    if result is None or not isinstance(calls, list) or len(calls) != 1:
        return None
    call = calls[0]
    if (
        not isinstance(call, dict)
        or _call_signature(call.get("function")) != result[:2]
    ):
        return None
    return _tool_result_message(call, result[2])


def _is_present(value: Any) -> bool:
    """Return True for a usable identifier (not None / not empty string)."""
    return value not in (None, "")


def _content_hash(row: dict[str, Any]) -> str:
    """Deterministic hash of a row, used when it has no explicit id."""
    payload = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
    return "hash_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _primary_identifier(row: dict[str, Any]) -> str:
    """Return a stable primary id for a dataset row.

    Prefers an explicit ``id``/``uuid``; otherwise a deterministic content hash.
    Unlike a streaming enumeration index, this key does not shift when
    ``--limit``/``--language-filter`` or the input order change, so ``--resume``
    stays correct across runs.
    """
    for field in ("id", "uuid"):
        value = row.get(field)
        if _is_present(value):
            return str(value)
    return _content_hash(row)


@with_retries
async def _post_chat(
    session: aiohttp.ClientSession,
    endpoint: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """POST one chat-completion request and return the parsed response.

    Wrapped by ``with_retries`` (adds a ``max_retries`` kwarg): transient
    failures — network errors and transient HTTP statuses (408/409/425/429/5xx)
    — are retried with exponential backoff. Permanent non-2xx replies (e.g.
    400/404) raise ``InvalidResponseError``, which ``with_retries`` never
    retries, so they fail fast. A non-2xx reply is surfaced with its status and
    a short body so the caller does not record a bare ``KeyError('choices')``.
    """
    async with session.post(endpoint, json=payload) as response:
        if not response.ok:
            body = (await response.text())[:500]
            message = f"HTTP {response.status} from {endpoint}: {body}"
            # Retry transient statuses (408/409/425/429/5xx); fail fast otherwise.
            if (
                response.status >= SERVER_ERROR_STATUS
                or response.status in RETRYABLE_HTTP_STATUSES
            ):
                raise RuntimeError(message)
            raise InvalidResponseError(message)
        return await response.json()


def build_boundary_sample(
    prompt_token_ids: list[int],
    completion_token_ids: list[int],
) -> tuple[list[int], list[int]]:
    """Build one training sample: prompt (loss_mask 0) + generated tokens (1).

    The generation boundary is the mask -- no ``{% generation %}`` markers, no regex.
    """
    input_ids = [*prompt_token_ids, *completion_token_ids]
    loss_mask = [0] * len(prompt_token_ids) + [1] * len(completion_token_ids)
    return input_ids, loss_mask


def _tool_result_message(tool_call: dict, content: str) -> dict[str, Any]:
    """Build the ``tool`` message that feeds a cached (off-policy) result back to
    the target, paired to the id of the call the target just generated."""
    message: dict[str, Any] = {"role": "tool", "content": content}
    call_id = tool_call.get("id")
    if call_id:
        message["tool_call_id"] = call_id
    return message


def sanitize_filename(name: str) -> str:
    """Sanitize a string to be safe for use in filenames."""
    name = re.sub(r'[/\\:*?"<>|]', "_", name)
    name = name.replace(" ", "_")
    return name.strip("._")


def load_seen(path: str) -> set[str]:
    """Read per-conversation IDs, falling back to ``id`` for pre-fan-out files."""
    seen: set[str] = set()
    if not Path(path).is_file():
        return seen

    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = obj.get("primary_id")
            if not _is_present(key):
                key = obj.get("id")
            if _is_present(key):
                seen.add(str(key))
    return seen


async def detect_server_model(endpoint: str, emit: Callable[[str], None]) -> str:
    """Automatically detect the model name from the vLLM server."""
    models_endpoint = endpoint.replace("/v1/chat/completions", "/v1/models")

    timeout = aiohttp.ClientTimeout(total=10)
    try:
        async with (
            aiohttp.ClientSession(timeout=timeout) as session,
            session.get(models_endpoint) as response,
        ):
            data = await response.json()
            models = data.get("data", [])
            if models:
                model_name = models[0]["id"]
                emit(f"Auto-detected model: {model_name}")
                return model_name
            raise ValueError("No models found at endpoint")
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(
            f"Failed to auto-detect model from {models_endpoint}: {e}\n"
            f"Please specify model with --model argument"
        ) from e


def log_regeneration_summary(
    stats: dict[str, Any], elapsed: float, emit: Callable[[str], None]
) -> None:
    n_convs = stats["ok"] + stats["errors"]
    emit(
        f"\nPipeline complete in {elapsed:.1f}s: {n_convs} conversations "
        f"({stats['ok']} ok, {stats['errors']} errors, "
        f"{stats['truncated']} truncated)"
    )
    if stats["requests"] > 0:
        rps = stats["requests"] / elapsed if elapsed > 0 else 0
        tps = int(stats["completion_tokens"] / elapsed) if elapsed > 0 else 0
        avg_latency = stats["total_request_s"] / stats["requests"] * 1000
        emit(
            f"Throughput: {rps:.1f} req/s, {tps} tok/s | "
            f"Avg request latency: {avg_latency:.0f} ms"
        )


def read_generation(
    data: dict[str, Any], sample_index: int, *, allow_empty_text: bool = False
) -> tuple[list[int], list[int], dict[str, Any], list | None]:
    """Validate a chat completion and build its token boundary and history message."""
    choice = data["choices"][0]
    message = choice["message"]
    content = message.get("content")
    tool_calls = message.get("tool_calls")

    # A tool call legitimately has empty content; only a wholly empty generation
    # corrupts the next prefix and must fail the conversation.
    if not content and not tool_calls and not allow_empty_text:
        raise ValueError(f"empty assistant generation (sample {sample_index})")

    prompt_token_ids = data.get("prompt_token_ids")
    completion_token_ids = choice.get("token_ids")
    if not prompt_token_ids or not completion_token_ids:
        raise ValueError(
            "endpoint returned no token ids; it must support return_token_ids"
        )

    input_ids, loss_mask = build_boundary_sample(prompt_token_ids, completion_token_ids)
    if tool_calls:
        # History keeps the parsed call; any generated <think> is supervised in
        # this row's completion tokens, not re-rendered.
        assistant_msg = {
            "role": "assistant",
            "content": content or "",
            "tool_calls": tool_calls,
        }
    else:
        assistant_msg = {"role": "assistant", "content": content or ""}

    return input_ids, loss_mask, assistant_msg, tool_calls


def _chat_completion_payload(
    *,
    prefix: list[dict[str, Any]],
    tools: list | None,
    model: str,
    max_tokens: int,
    sampling_params: dict[str, Any],
) -> dict[str, Any]:
    """Build one request, preserving owned keys and the live conversation prefix."""
    payload: dict[str, Any] = {
        # Spread first: the keys below must not be overridden by sampling params.
        **sampling_params,
        "model": model,
        "messages": prefix,
        "max_tokens": max_tokens,
        "return_token_ids": True,  # prompt_token_ids + completion token_ids
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    return payload


async def regenerate_turns(
    post_fn,
    item: dict[str, Any],
    *,
    model: str,
    max_tokens: int,
    sampling_params: dict[str, Any],
    samples: list[dict[str, Any]],
    format_sample,
    max_context_tokens: int | None = None,
) -> bool:
    """Append each generation, then replay its matching tool reply if available.

    The formatter receives the response, current history, and generation index.
    It can await HS transfer before returning the row, history message and calls.
    """
    prefix = []
    results_by_turn = item.get("tool_results") or {}
    for turn_index, turn in enumerate(item["turns"]):
        role = "system" if turn["role"] == "system" else "user"
        prefix.append({"role": role, "content": turn["content"]})
        if role == "system":
            continue
        results = iter(results_by_turn.get(turn_index, ()))
        while True:
            payload = _chat_completion_payload(
                prefix=prefix,
                tools=item.get("tools"),
                model=model,
                max_tokens=max_tokens,
                sampling_params=sampling_params,
            )
            data = await post_fn(payload)
            formatted = format_sample(data, prefix, len(samples))
            if inspect.isawaitable(formatted):
                formatted = await formatted
            sample, assistant, calls = formatted
            samples.append(sample)
            prefix.append(assistant)
            if max_context_tokens is not None:
                prompt = data.get("prompt_token_ids") or []
                completion = data["choices"][0].get("token_ids") or []
                if len(prompt) + len(completion) > max_context_tokens:
                    return True
            if not calls:
                break
            reply = next_cached_tool_result(calls, results)
            if reply is None:
                return True
            prefix.append(reply)
    return False


def prepare_regeneration_row(
    row: dict[str, Any], config: DatasetConfig, extract_conversation: Callable
) -> tuple[dict[str, Any], list[dict[str, Any]], TurnResults] | None:
    """Apply the preset to the raw row and extract matched turns from the result."""
    if config.filter_fn is not None and not config.filter_fn(row):
        return None
    normalized = {**row, **config.normalize_fn(row)} if config.normalize_fn else row
    turns, tool_results = extract_conversation(normalized, config.prompt_field)
    if not turns:
        return None
    return normalized, turns, tool_results


def _write_regeneration_error(fh, primary_id, index, exc, completed, endpoint):
    record = {
        "id": primary_id,
        "metadata": {
            "idx": index,
            "error": repr(exc),
            "generations_completed": completed,
            "endpoint": endpoint,
        },
    }
    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    fh.flush()


def iter_regeneration_items(
    rows,
    config,
    *,
    prepare_row,
    seen_ids,
    language_filter,
    limit,
    error_file,
    endpoint,
    logger,
    stats,
    progress,
) -> Iterator[dict[str, Any]]:
    """Yield eligible rows in input order, applying the limit after all filters."""
    accepted = 0
    for index, row in enumerate(rows):
        if limit is not None and accepted >= limit:
            break
        if language_filter and row.get("language") != language_filter:
            continue
        prepared = prepare_row(row, config)
        if prepared is None:
            continue
        primary_id = _primary_identifier(row)
        if primary_id in seen_ids:
            continue
        normalized, turns, tool_results = prepared
        try:
            tools = extract_tools(normalized)
        except ValueError as exc:
            logger.warning(
                "Skipping row %s: input tool schema is broken (%s)", primary_id, exc
            )
            _write_regeneration_error(error_file, primary_id, index, exc, 0, endpoint)
            stats["errors"] += 1
            progress.update(1)
            continue

        accepted += 1
        yield {
            "idx": index,
            "primary_id": primary_id,
            "turns": turns,
            "tools": tools,
            "tool_results": tool_results,
        }


async def process_regeneration_queue(
    queue, generate, *, out_fh, err_fh, endpoint: str, progress, stats, clock
) -> None:
    """Regenerate one conversation at a time, keeping failed rows out of training."""
    while True:
        item = await queue.get()
        if item is None:
            queue.task_done()
            return

        conv_id = item["primary_id"]
        # Held by the caller so a mid-conversation failure can still report how
        # many rows had been completed.
        samples: list[dict[str, Any]] = []
        try:
            truncated = await generate(item, samples)
            for sample in samples:
                out_fh.write(json.dumps(sample, ensure_ascii=False) + "\n")
                usage = sample.get("metadata", {}).get("usage", {})
                stats["completion_tokens"] += usage.get("completion_tokens", 0)
            out_fh.flush()
            if samples:
                stats["ok"] += 1
            if truncated:
                stats["truncated"] += 1
        except Exception as e:
            _write_regeneration_error(
                err_fh, conv_id, item["idx"], e, len(samples), endpoint
            )
            stats["errors"] += 1
        finally:
            elapsed = clock() - stats["start_time"]
            postfix = {
                "ok": stats["ok"],
                "err": stats["errors"],
                "trunc": stats["truncated"],
            }
            if elapsed > 0 and stats["requests"] > 0:
                postfix["rps"] = f"{stats['requests'] / elapsed:.1f}"
                postfix["tps"] = f"{stats['completion_tokens'] / elapsed:.0f}"
            progress.set_postfix(postfix, refresh=False)
            progress.update(1)
            queue.task_done()
