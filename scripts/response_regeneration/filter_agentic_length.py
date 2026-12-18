#!/usr/bin/env python3
"""Keep whole Agent trajectories in [12,288, 16,384] target-rendered tokens.

Use --stage source before resampling, then --stage resampled for final length
validation and Arrow export. This script never generates model responses.
"""

import argparse
import copy
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from agentic_prefix import decoded, dumps, normalize_source
from api_resample import positive_int, sha256_file
from encode_agentic_dsv4 import (
    add_target_arguments,
    connect_target,
    encode_normalized,
    renderer_messages,
    save_arrow,
    validate_sample_metadata,
)

POLICY = "agentic-whole-trajectory-12k-16k-v1"
META_KEY = "trajectory_length_filter"
TRAINING_LIMIT = 16384


class InvalidRecordError(ValueError):
    """A source record fails schema or requested-data validation."""


def prepare_ultradata(row):
    import prepare_ultradata as preparation  # noqa: PLC0415

    metadata = decoded(row.get("metadata") or {})
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    audit = metadata.get(preparation.META_KEY)
    fingerprint = sha256_file(Path(preparation.__file__))
    if audit is None:
        row = preparation.adapt_source(row)
        audit = row["metadata"][preparation.META_KEY]
        audit["adapter_sha256"] = fingerprint
    elif (
        not isinstance(audit, dict)
        or audit.get("policy") != preparation.POLICY
        or audit.get("adapter_sha256") != fingerprint
    ):
        raise ValueError("Unsupported or stale prepared UltraData policy")
    if not isinstance(row.get("messages"), list) or any(
        not isinstance(message, dict) for message in row["messages"]
    ):
        raise ValueError("Prepared UltraData messages must be objects in an array")
    targets = [
        i
        for i, message in enumerate(row["messages"])
        if message["role"] == "assistant" and message.get("loss") is not False
    ]
    if not targets or audit.get("target_indices") != targets:
        raise ValueError("Prepared targets disagree with message loss flags")
    return row


def prepare_row(row, source_format, *, stage, thinking):
    """Normalize for validation, without selecting or cutting message prefixes."""
    try:
        if not isinstance(row, dict):
            raise ValueError("Each input row must be an object")
        result = copy.deepcopy(row)
        if stage == "source" and source_format == "ultradata":
            result = prepare_ultradata(result)
        source_id, messages, tools, positions, _ = normalize_source(result)
        metadata = decoded(result.get("metadata") or {})
        if stage == "resampled":
            validate_sample_metadata(metadata, messages, positions, thinking)
        elif metadata.get("mode") == "assistant-prefix":
            raise ValueError("API sample input requires --stage resampled")
        result["id"] = source_id
        result["metadata"] = metadata
        return result, renderer_messages(messages, thinking=thinking), tools
    except (TypeError, ValueError, KeyError) as exc:
        raise InvalidRecordError(str(exc)) from exc


def measure_row(messages, tools, tokenizer, *, stage, thinking):
    """Backend/renderer failures propagate; never count them as bad source rows."""
    if stage == "resampled":
        encoded = encode_normalized(
            messages, tools, tokenizer, thinking=thinking, max_length=sys.maxsize
        )
        return encoded["seq_len"], encoded
    token_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=False,
        tools=tools,
        thinking=thinking,
        enable_thinking=thinking,
        drop_thinking=False,
        reasoning_effort=None,
    )
    if not token_ids:
        raise ValueError("Target renderer returned an empty trajectory")
    return len(token_ids), None


def filter_jsonl(  # noqa: C901 -- One streaming pass with a per-row decision audit.
    inputs,
    output,
    tokenizer,
    *,
    stage="source",
    source_format="native",
    thinking=True,
    min_tokens=12288,
    max_tokens=16384,
    invalid_source="skip",
):
    """Write into an already-created, empty output directory; never overwrite."""
    if not 0 < min_tokens <= max_tokens <= TRAINING_LIMIT:
        raise ValueError("Require 0 < min_tokens <= max_tokens <= 16384")
    if stage not in {"source", "resampled"}:
        raise ValueError("Unsupported filtering stage")
    counts, reasons, seen, sources = Counter(), Counter(), set(), []
    started = time.monotonic()
    selected = output / "selected.jsonl.partial"
    decisions = output / "decisions.jsonl.partial"
    tokens = output / "tokens.jsonl.partial"
    token_file = tokens.open("x", encoding="utf-8") if stage == "resampled" else None
    try:
        with (
            selected.open("x", encoding="utf-8") as destination,
            decisions.open("x", encoding="utf-8") as audit,
        ):
            for path in inputs:
                digest = hashlib.sha256()
                file_rows = 0
                with path.open("rb") as source:
                    for line_number, raw_line in enumerate(source, 1):
                        digest.update(raw_line)
                        if not raw_line.strip():
                            continue
                        counts["input_rows"] += 1
                        file_rows += 1
                        decision = {"input": str(path), "line": line_number}
                        try:
                            raw = json.loads(raw_line.decode("utf-8-sig"))
                            row, messages, tools = prepare_row(
                                raw, source_format, stage=stage, thinking=thinking
                            )
                            if row["id"] in seen:
                                raise InvalidRecordError("Duplicate source/sample ID")
                            seen.add(row["id"])
                        except (
                            InvalidRecordError,
                            UnicodeError,
                            json.JSONDecodeError,
                        ) as exc:
                            counts["invalid_rows"] += 1
                            reasons[str(exc)] += 1
                            decision.update(status="invalid", error=str(exc))
                            audit.write(dumps(decision) + "\n")
                            if invalid_source == "error":
                                raise ValueError(
                                    f"{path}:{line_number}: {exc}"
                                ) from exc
                            continue
                        # All tokenization errors stop the run. A failed endpoint
                        # must not silently turn an entire dataset into rejects.
                        length, encoded = measure_row(
                            messages,
                            tools,
                            tokenizer,
                            stage=stage,
                            thinking=thinking,
                        )
                        status = (
                            "too_short"
                            if length < min_tokens
                            else "too_long"
                            if length > max_tokens
                            else "selected"
                        )
                        counts[status] += 1
                        decision.update(id=row["id"], tokens=length, status=status)
                        audit.write(dumps(decision) + "\n")
                        if status == "selected":
                            row["metadata"][META_KEY] = {
                                "policy": POLICY,
                                "stage": stage,
                                "tokens": length,
                                "min_tokens": min_tokens,
                                "max_tokens": max_tokens,
                                "whole_record": True,
                            }
                            destination.write(dumps(row) + "\n")
                            if token_file is not None:
                                token_file.write(dumps(encoded) + "\n")
                        if counts["input_rows"] % 100 == 0:
                            print(
                                dumps(
                                    {
                                        **counts,
                                        "elapsed_seconds": round(
                                            time.monotonic() - started, 1
                                        ),
                                    }
                                ),
                                flush=True,
                            )
                sources.append(
                    {
                        "path": str(path),
                        "sha256": digest.hexdigest(),
                        "rows": file_rows,
                    }
                )
    finally:
        if token_file is not None:
            token_file.close()
    for path in [selected, decisions, *([tokens] if stage == "resampled" else [])]:
        path.replace(path.with_suffix(""))
    return {
        "counts": dict(counts),
        "invalid_reasons": dict(reasons),
        "sources": sources,
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    parser.add_argument("--stage", choices=["source", "resampled"], default="source")
    parser.add_argument(
        "--source-format", choices=["native", "ultradata"], default="native"
    )
    parser.add_argument("--min-tokens", type=positive_int, default=12288)
    parser.add_argument("--max-tokens", type=positive_int, default=16384)
    parser.add_argument(
        "--thinking", choices=["enabled", "disabled"], default="enabled"
    )
    parser.add_argument("--invalid-source", choices=["skip", "error"], default="skip")
    add_target_arguments(parser)
    args = parser.parse_args(argv)
    if not 0 < args.min_tokens <= args.max_tokens <= TRAINING_LIMIT:
        parser.error("Require 0 < --min-tokens <= --max-tokens <= 16384")
    if args.stage == "resampled" and args.source_format != "native":
        parser.error("Use --source-format native for exported API samples")
    args.enable_thinking = args.thinking == "enabled"
    return args


def execute(args):
    inputs = [path.resolve(strict=True) for path in args.input]
    if len(set(inputs)) != len(inputs) or any(not path.is_file() for path in inputs):
        raise ValueError("Inputs must be distinct existing JSONL files")
    output = args.output.resolve()
    if output.exists():
        raise ValueError("Output already exists; choose a new directory")
    if args.stage == "resampled":
        import datasets  # noqa: PLC0415
    tokenizer, identity = connect_target(args)
    output.mkdir(parents=True)
    report = {
        "policy": POLICY,
        "status": "running",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "stage": args.stage,
        "source_format": args.source_format,
        "target": identity,
        "renderer": "vllm-0.26.0-deepseek_v4",
        "min_tokens": args.min_tokens,
        "max_tokens": args.max_tokens,
        "thinking": args.thinking,
        "length_policy": "exclude-whole-record-without-truncation",
        "source_scope": "all messages, tools, and existing reasoning",
        "resampled_scope": "history plus new final assistant, including reasoning",
        "api_generation_token_ids_verified": False,
        "script_sha256": sha256_file(__file__),
        "helper_sha256": {
            name: sha256_file(Path(__file__).with_name(name))
            for name in (
                "agentic_prefix.py",
                "prepare_ultradata.py",
                "encode_agentic_dsv4.py",
            )
        },
    }
    manifest = output / "filter.json"
    manifest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    try:
        statistics = filter_jsonl(
            inputs,
            output,
            tokenizer,
            stage=args.stage,
            source_format=args.source_format,
            thinking=args.enable_thinking,
            min_tokens=args.min_tokens,
            max_tokens=args.max_tokens,
            invalid_source=args.invalid_source,
        )
        report["statistics"] = statistics
        report["selected_sha256"] = sha256_file(output / "selected.jsonl")
        if args.stage == "resampled" and statistics["counts"].get("selected", 0):
            save_arrow(output, datasets)
            report["training"] = {
                "arrow": str(output / "arrow"),
                "external_arrow_required": True,
                "required_total_seq_len": args.max_tokens,
                "mask_policy": "new-assistant-only-including-renderer-eos",
            }
        report["status"] = "complete"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(statistics, indent=2))
    return 0


def main():
    try:
        return execute(parse_args())
    except (ValueError, OSError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
