#!/usr/bin/env python3
"""Prepare UltraData Agent trajectories for V4F; local files only, no API calls."""

import argparse
import copy
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from agentic_prefix import (
    decoded,
    dumps,
    link_tool_result,
    normalize_message,
    normalize_source,
    normalize_tools,
)
from api_resample import sha256_file

POLICY = "ultradata-v4f-v1"
META_KEY = "ultradata_v4f"
CODEX_IDENTITY = (
    "You are Codex, based on GPT-5. You are running as a coding agent in the "
    "Codex CLI on a user's computer."
)
NEUTRAL_IDENTITY = (
    "You are a coding assistant working in a command-line environment "
    "on a user's computer."
)
XML_GUIDANCE = (
    "You are provided with function signatures within  XML tags:\n\n\n"
    "Tool usage guidelines:\n"
    "- You may call zero or more functions. If no function calls are needed, "
    "just answer normally and do not include any <function ... </function>.\n"
    "- When calling a function, return an XML object within "
    "<function ... </function> using:\n"
    '<function name="function-name"><param name="param-name">'
    "param-value</param></function>\n"
    "- param-value may be multi-line. If it contains <, & or newline characters, "
    'wrap it in a CDATA block: <param name="param-name">'
    "<![CDATA[...multi-line value...]]></param>"
)
API_GUIDANCE = (
    "The available functions are provided in the API tools field.\n"
    "Invoke functions through structured tool_calls, using their declared names "
    "and JSON arguments. Do not render tool invocations as XML or ordinary "
    "answer text. When no tool call is needed, answer normally."
)
RESULT_HEADER = re.compile(r"\AExecution output of \[([\w.-]+)\]:\r?\n")


def adapt_system(text, changes):
    """Rewrite only the observed identity and protocol, never task/tool content."""
    if text.startswith(CODEX_IDENTITY):
        text = NEUTRAL_IDENTITY + text[len(CODEX_IDENTITY) :]
        changes["codex_identity_replaced"] += 1
    # Accept LF/CRLF while preserving the rest of the system message verbatim.
    for block in (XML_GUIDANCE, XML_GUIDANCE.replace("\n", "\r\n")):
        if block in text:
            text = text.replace(block, API_GUIDANCE)
            changes["xml_protocol_replaced"] += 1
    if "return an XML object within <function" in text:
        raise ValueError("Unrecognized XML tool protocol; inspect the system prompt")
    return text


def adapt_source(row):  # noqa: C901 -- Explicit per-turn validation and audit.
    """Return one normalized conversation, target indices and an audit record."""
    if not isinstance(row, dict):
        raise ValueError("Each source row must be an object")
    result = copy.deepcopy(row)
    metadata = decoded(result.get("metadata") or {})
    if not isinstance(metadata, dict) or META_KEY in metadata:
        raise ValueError("Invalid metadata or input is already prepared")
    tools = normalize_tools(result.get("tools"))
    raw_messages = decoded(result.get("messages"))
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("Expected a non-empty messages array")
    messages, original_indices, pending = [], [], {}
    changes = Counter()
    saw_user = False
    for original_index, encoded in enumerate(raw_messages):
        raw = decoded(encoded)
        if not isinstance(raw, dict):
            raise ValueError("Expected a message object")
        role = raw.get("role")
        if "loss" in raw and type(raw["loss"]) is not bool:
            raise ValueError("loss must be boolean when present")
        message = normalize_message(raw, tools, original_index)
        if role == "system":
            message["content"] = adapt_system(message["content"], changes)
        if role == "user":
            saw_user = True
        if role == "assistant" and not saw_user:
            if raw.get("loss") is not False or message.get("tool_calls"):
                raise ValueError("Only loss=false opening greetings can be excluded")
            if pending:
                raise ValueError("Opening greeting interrupts pending tool results")
            changes["opening_assistants_excluded"] += 1
            continue
        if role == "tool":
            # This is an explicit wrapper in Code-Agent results, not positional
            # pairing. Repeated calls to the same function remain ambiguous.
            match = RESULT_HEADER.match(message["content"])
            if match:
                hint = match[1]
                if message.get("name") and message["name"] != hint:
                    raise ValueError("Tool result header disagrees with its name")
                message["name"] = hint
                changes["tool_result_name_headers"] += 1
            missing_id = not message.get("tool_call_id")
            link_tool_result(message, pending)
            changes["tool_result_ids_added"] += int(missing_id)
        elif pending:
            raise ValueError("Missing tool results before the next conversation turn")
        if role == "assistant":
            for call in message.get("tool_calls", []):
                pending[call["id"]] = call["function"]["name"]
            if "loss" in raw:
                message["loss"] = raw["loss"]
            if raw.get("loss") is False:
                changes["masked_assistant_positions"] += 1
        messages.append(message)
        original_indices.append(original_index)
    result.update(messages=messages, tools=tools)
    # Keep the source ID stable even when the original row has no UUID.
    result["id"] = str(
        row.get("id")
        or row.get("uuid")
        or metadata.get("uuid")
        or hashlib.sha256(dumps(row).encode()).hexdigest()
    )
    _, _, _, positions, _ = normalize_source(result)
    targets = [i for i in positions if messages[i].get("loss") is not False]
    if not targets:
        raise ValueError("No unmasked assistant sampling targets")
    metadata[META_KEY] = {
        "policy": POLICY,
        "original_row_sha256": hashlib.sha256(dumps(row).encode()).hexdigest(),
        "original_message_indices": original_indices,
        "target_indices": targets,
        "changes": dict(changes),
    }
    result["metadata"] = metadata
    return result


def prepare(inputs, output, *, limit=None, invalid_source="skip"):  # noqa: C901 -- Streaming audit and per-row failures.
    """Stream shards without expanding each prefix into another long row."""
    inputs = [Path(path).resolve(strict=True) for path in inputs]
    if len(set(inputs)) != len(inputs):
        raise ValueError("Duplicate input paths")
    output = Path(output).resolve()
    temporary = Path(str(output) + ".partial")
    rejected = Path(str(output) + ".rejected.jsonl")
    report_path = Path(str(output) + ".preparation.json")
    artifacts = (output, temporary, rejected, report_path)
    if any(path in inputs or path.exists() for path in artifacts):
        raise ValueError(
            "Choose new output paths; input and existing files are preserved"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    counts, reasons, changes, seen = Counter(), Counter(), Counter(), set()
    sources = []
    adapter_sha256 = sha256_file(__file__)
    with (
        temporary.open("x", encoding="utf-8") as destination,
        rejected.open("x", encoding="utf-8") as rejects,
    ):
        for path in inputs:
            digest = hashlib.sha256()
            source_rows = 0
            exhausted = True
            with path.open("rb") as source:
                for line_number, raw_line in enumerate(source, 1):
                    if limit is not None and counts["source_rows"] >= limit:
                        exhausted = False
                        break
                    digest.update(raw_line)
                    if not raw_line.strip():
                        continue
                    counts["source_rows"] += 1
                    source_rows += 1
                    try:
                        text = raw_line.decode(
                            "utf-8-sig" if line_number == 1 else "utf-8"
                        )
                        adapted = adapt_source(json.loads(text))
                        if adapted["id"] in seen:
                            raise ValueError("Duplicate source ID across input shards")
                    except (ValueError, TypeError) as error:
                        counts["rejected_rows"] += 1
                        reasons[str(error)] += 1
                        rejects.write(
                            dumps(
                                {
                                    "input": str(path),
                                    "line": line_number,
                                    "error": str(error),
                                }
                            )
                            + "\n"
                        )
                        if invalid_source == "error":
                            raise ValueError(
                                f"{path}:{line_number}: {error}"
                            ) from error
                        continue
                    seen.add(adapted["id"])
                    audit = adapted["metadata"][META_KEY]
                    audit.update(
                        input=str(path), line=line_number, adapter_sha256=adapter_sha256
                    )
                    destination.write(dumps(adapted) + "\n")
                    counts["accepted_rows"] += 1
                    counts["sampling_targets"] += len(audit["target_indices"])
                    changes.update(audit["changes"])
            sources.append(
                {
                    "path": str(path),
                    "read_sha256": digest.hexdigest(),
                    "whole_file_read": exhausted,
                    "source_rows": source_rows,
                }
            )
            if limit is not None and counts["source_rows"] >= limit:
                break
    temporary.replace(output)
    report = {
        "policy": POLICY,
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "adapter_sha256": adapter_sha256,
        "input_files": sources,
        "output": str(output),
        "output_sha256": sha256_file(output),
        "counts": dict(counts),
        "changes": dict(changes),
        "rejection_reasons": dict(reasons),
        "api_requests_made": 0,
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--limit", type=int, help="First N source rows across all shards"
    )
    parser.add_argument("--invalid-source", choices=["error", "skip"], default="skip")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be greater than zero")
    try:
        report = prepare(
            args.input,
            args.output,
            limit=args.limit,
            invalid_source=args.invalid_source,
        )
    except (OSError, ValueError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["counts"].get("sampling_targets", 0) else 2


if __name__ == "__main__":
    raise SystemExit(main())
