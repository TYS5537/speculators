#!/usr/bin/env python3
"""Convert API assistant-prefix samples to explicitly external DSV4 training Arrow.

Uses the validated target server's renderer; never calls Chat Completions.
Only the last, newly generated assistant continuation receives loss_mask=1.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from agentic_prefix import decoded, dumps, normalize_source
from api_resample import positive, positive_int, sha256_file


def validate_sample_metadata(metadata, messages, positions, thinking):
    if (
        metadata.get("mode") != "assistant-prefix"
        or metadata.get("status") != "complete"
    ):
        raise ValueError("Requires complete assistant-prefix API samples")
    parameters = metadata.get("request_parameters")
    if not isinstance(parameters, dict) or not isinstance(
        parameters.get("thinking"), dict
    ):
        raise ValueError("Missing API thinking request parameters")
    if parameters["thinking"].get("type") != ("enabled" if thinking else "disabled"):
        raise ValueError("Thinking mode differs from the API request")
    index = metadata.get("target_message_index")
    if type(index) is not int or index != len(messages) - 1 or positions[-1] != index:
        raise ValueError("Target must be the final assistant message")


def renderer_messages(messages, *, thinking):
    # The pinned V4 renderer consumes `reasoning`, unlike the Ark wire format.
    for message in messages:
        reasoning = message.pop("reasoning_content", None)
        if reasoning and not thinking:
            raise ValueError("Thinking-disabled conversion would discard reasoning")
        if reasoning is not None:
            message["reasoning"] = reasoning
    return messages


def encode_sample(row, tokenizer, *, thinking, max_length):
    _, messages, tools, positions, _ = normalize_source(row)
    metadata = decoded(row.get("metadata") or {})
    validate_sample_metadata(metadata, messages, positions, thinking)
    return encode_normalized(
        renderer_messages(messages, thinking=thinking),
        tools,
        tokenizer,
        thinking=thinking,
        max_length=max_length,
    )


def encode_normalized(messages, tools, tokenizer, *, thinking, max_length):
    """Encode a validated trajectory with exactly one final assistant target."""
    options = {
        "tools": tools,
        "thinking": thinking,
        "enable_thinking": thinking,
        "drop_thinking": not bool(tools),
        "reasoning_effort": None,
    }
    prefix = tokenizer.apply_chat_template(messages[:-1], **options)
    completed = tokenizer.apply_chat_template(
        messages, add_generation_prompt=False, **options
    )
    if (
        not prefix
        or len(completed) <= len(prefix)
        or completed[: len(prefix)] != prefix
    ):
        raise ValueError(
            "Target renderer changed prompt tokens; refusing unsafe loss mask"
        )
    # The pinned vLLM 0.26.0 V4 encoder closes complete assistant messages,
    # including tool-call messages, with checkpoint EOS. Never append one here.
    eos = tokenizer.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    if completed[-1] not in eos:
        raise ValueError("Rendered complete assistant message lacks checkpoint EOS")
    if len(completed) > max_length:
        return None  # Whole-sample exclusion: never cut tool JSON or reasoning.
    return {
        "input_ids": completed,
        "loss_mask": [0] * len(prefix) + [1] * (len(completed) - len(prefix)),
        "seq_len": len(completed),
    }


def convert_jsonl(source, destination, sample_ids, tokenizer, *, thinking, max_length):
    stats = {"input_samples": 0, "written_samples": 0, "overlength_samples": 0}
    with (
        source.open(encoding="utf-8-sig") as inputs,
        destination.open("x", encoding="utf-8") as tokens,
        sample_ids.open("x", encoding="utf-8") as ids,
    ):
        for line_number, line in enumerate(inputs, 1):
            if not line.strip():
                continue
            stats["input_samples"] += 1
            try:
                row = json.loads(line)
                encoded = encode_sample(
                    row, tokenizer, thinking=thinking, max_length=max_length
                )
                if encoded is None:
                    stats["overlength_samples"] += 1
                    continue
                source_info = decoded(row["metadata"])["source"]
                sample = dumps({"id": row["id"], "source": source_info})
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"Input line {line_number}: {exc}") from exc
            tokens.write(dumps(encoded) + "\n")
            ids.write(sample + "\n")
            stats["written_samples"] += 1
    if not stats["written_samples"]:
        raise ValueError("No complete samples fit --max-seq-length")
    stats["overlength_rate"] = stats["overlength_samples"] / stats["input_samples"]
    return stats


def add_target_arguments(parser):
    parser.add_argument("--model-path", required=True, help="Local target checkpoint")
    parser.add_argument(
        "--dsv4-tokenizer-endpoint", required=True, help="Target server root URL"
    )
    parser.add_argument("--dsv4-served-model-name", required=True)
    parser.add_argument("--dsv4-hs-manifest", required=True)
    parser.add_argument("--dsv4-tokenizer-timeout", type=positive, default=60)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    add_target_arguments(parser)
    parser.add_argument("--thinking", choices=["enabled", "disabled"], required=True)
    parser.add_argument("--max-seq-length", type=positive_int, default=16384)
    args = parser.parse_args(argv)
    args.enable_thinking = args.thinking == "enabled"
    return args


def connect_target(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from speculators_dsv4 import preprocessing  # noqa: PLC0415
    from speculators_dsv4.contract import inspect_checkpoint  # noqa: PLC0415

    report = inspect_checkpoint(args.model_path)
    encoder = preprocessing.connect_encoder(args, report)
    return encoder.tokenizer, preprocessing.data_identity(report)


def save_arrow(output, datasets):
    dataset = datasets.Dataset.from_json(
        str(output / "tokens.jsonl"),
        cache_dir=str(output / "cache"),
        features=datasets.Features(
            {
                "input_ids": datasets.Sequence(datasets.Value("int64")),
                "loss_mask": datasets.Sequence(datasets.Value("int8")),
                "seq_len": datasets.Value("int64"),
            }
        ),
    )
    dataset.save_to_disk(str(output / "arrow"))


def execute(args):
    import datasets  # noqa: PLC0415

    source = args.input.resolve(strict=True)
    output = args.output.resolve()
    if output.exists():
        raise ValueError("Output directory already exists; choose a new directory")
    tokenizer, identity = connect_target(args)
    output.mkdir(parents=True)
    stats = convert_jsonl(
        source,
        output / "tokens.jsonl",
        output / "sample_ids.jsonl",
        tokenizer,
        thinking=args.enable_thinking,
        max_length=args.max_seq_length,
    )
    save_arrow(output, datasets)
    provenance = {
        "format": "api-agentic-prefix-external-arrow-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
        "source_sha256": sha256_file(source),
        "script_sha256": sha256_file(__file__),
        "helper_sha256": sha256_file(Path(__file__).with_name("agentic_prefix.py")),
        "target": identity,
        "renderer": "vllm-0.26.0-deepseek_v4",
        "mask_policy": "new-assistant-only-including-renderer-eos",
        "thinking": args.thinking,
        "max_seq_length": args.max_seq_length,
        "overlength_policy": "exclude-whole-sample",
        "api_generation_token_ids_verified": False,
        "options": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "statistics": stats,
    }
    (output / "conversion.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, indent=2))
    print(f"Training data: {output / 'arrow'} (requires --dsv4-external-arrow)")
    return 0


def main():
    try:
        return execute(parse_args())
    except (ValueError, OSError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
