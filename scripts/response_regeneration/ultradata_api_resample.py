#!/usr/bin/env python3
"""Resample prepared UltraData with the existing API client and loss-aware targets.

Use --mode assistant-prefix and the usual api_resample.py CLI arguments.
Run prepare_ultradata.py first. No tools execute, including shell/apply_patch.
"""

import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import agentic_prefix
import api_resample
from prepare_ultradata import META_KEY, POLICY


class UltraDataCheckpoint(agentic_prefix.PrefixCheckpoint):
    def __init__(self, path, identity):
        identity["ultradata_adapter"] = {
            "policy": POLICY,
            "runner_sha256": api_resample.sha256_file(__file__),
            "preparer_sha256": api_resample.sha256_file(
                Path(__file__).with_name("prepare_ultradata.py")
            ),
        }
        self.adapter_counts = Counter()
        super().__init__(path, identity)

    def ingest(self, path, limit):
        super().ingest(path, limit)
        self.adapter_counts.clear()
        with self.db:
            for source_id, encoded in self.db.execute(
                "SELECT id, raw FROM prefix_sources"
            ):
                raw = json.loads(encoded)
                audit = (raw.get("metadata") or {}).get(META_KEY) or {}
                if audit.get("policy") != POLICY:
                    raise ValueError(
                        "Run prepare_ultradata.py before using the UltraData runner"
                    )
                if (
                    audit.get("adapter_sha256")
                    != self.identity["ultradata_adapter"]["preparer_sha256"]
                ):
                    raise ValueError(
                        "Preparation script changed; prepare again into a new output"
                    )
                indices = [
                    i
                    for i, message in enumerate(raw["messages"])
                    if message["role"] == "assistant"
                    and message.get("loss") is not False
                ]
                if not indices or audit.get("target_indices") != indices:
                    raise ValueError(
                        "Prepared target indices disagree with message loss flags"
                    )
                self.adapter_counts.update(audit.get("changes", {}))
                excluded = [
                    (source_id, i)
                    for i, message in enumerate(raw["messages"])
                    if message["role"] == "assistant" and message.get("loss") is False
                ]
                self.db.executemany(
                    "DELETE FROM prefix_samples WHERE source_id=? "
                    "AND assistant_index=? AND status='pending'",
                    excluded,
                )

    def save_response(self, ordinal, data):
        _, _, _, tools, _ = self.load(ordinal)
        error = None
        try:
            assistant, status = agentic_prefix.parse_response(data, tools)
            if status == "complete" and not assistant.get("tool_calls"):
                match = re.match(
                    r"""\s*(?:```(?:xml)?\s*)?<function\s+name=["']([^"']+)["']""",
                    assistant["content"],
                )
                if match and match[1] in {t["function"]["name"] for t in tools}:
                    raise ValueError(
                        "XML tool invocation returned as text; "
                        "expected structured tool_calls"
                    )
        except (ValueError, TypeError) as exc:
            assistant, status, error = None, "invalid", str(exc)
        # Classify before the single durable commit: a process interruption must
        # never leave an XML call saved as a completed training label.
        with self.db:
            self.db.execute(
                "UPDATE prefix_samples SET status=?, assistant=?, response=?, "
                "received_at=?, error=?, account_id=? WHERE ordinal=?",
                (
                    status,
                    agentic_prefix.dumps(assistant),
                    agentic_prefix.dumps(data),
                    datetime.now(timezone.utc).isoformat(),
                    error,
                    getattr(data, "account_id", None),
                    ordinal,
                ),
            )

    def export(self, output, identity):
        summary = super().export(output, identity)
        summary["ultradata_preparation"] = dict(self.adapter_counts)
        return summary


def execute(args):
    if args.mode != "assistant-prefix":
        raise ValueError("UltraData requires --mode assistant-prefix")
    # The existing CLI imports this class when execution starts. Scope the
    # bridge to this standalone runner and restore it even on failure, keeping
    # the existing client and all Nemotron scripts unchanged.
    original = agentic_prefix.PrefixCheckpoint
    agentic_prefix.PrefixCheckpoint = UltraDataCheckpoint
    try:
        return api_resample.execute(args)
    finally:
        agentic_prefix.PrefixCheckpoint = original


def main():
    try:
        return execute(api_resample.parse_args())
    except (OSError, ValueError, TypeError, api_resample.PauseRunError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
