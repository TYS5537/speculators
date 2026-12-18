"""Length boundaries, source integrity, and training export; no model requests."""

# ruff: noqa: PT009, PT027 -- Runnable with stdlib unittest only.

import copy
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SCRIPTS = Path(__file__).parents[2] / "scripts" / "response_regeneration"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS.parents[1] / "src"))
import filter_agentic_length as filtering  # noqa: E402
from ultradata_api_resample import UltraDataCheckpoint  # noqa: E402


def source(length=14000, source_id="trajectory"):
    return {
        "id": source_id,
        "tools": [
            {
                "type": "function",
                "function": {"name": "lookup", "parameters": {"type": "object"}},
            }
        ],
        "messages": [
            {"role": "system", "content": str(length)},
            {"role": "user", "content": "Find the answer."},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Original reasoning",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": "Tool observation"},
            {"role": "assistant", "content": "Original final answer"},
        ],
    }


def resampled(length=14000, source_id="sample"):
    row = source(length, source_id)
    row["metadata"] = {
        "mode": "assistant-prefix",
        "status": "complete",
        "target_message_index": 4,
        "request_parameters": {"thinking": {"type": "enabled"}},
        "source": {"id": "trajectory"},
    }
    return row


class Tokenizer:
    eos_token_id = 9

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **options):
        self.calls.append((copy.deepcopy(messages), copy.deepcopy(options)))
        if options.get("add_generation_prompt", True):
            return [1] * 100
        return [1] * (int(messages[0]["content"]) - 1) + [self.eos_token_id]


class LengthFilterTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.input = self.root / "source.jsonl"
        self.output = self.root / "output"
        self.output.mkdir()

    def write_rows(self, rows):
        self.input.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    def run_filter(self, rows, tokenizer=None, **kwargs):
        self.write_rows(rows)
        report = filtering.filter_jsonl(
            [self.input], self.output, tokenizer or Tokenizer(), **kwargs
        )
        selected = [
            json.loads(line)
            for line in (self.output / "selected.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        return report, selected

    def test_inclusive_bounds_exclude_whole_records_without_truncating(self):
        rows = [source(n, str(n)) for n in (12287, 12288, 16384, 16385)]
        original = copy.deepcopy(rows)
        report, selected = self.run_filter(rows)
        self.assertEqual([row["id"] for row in selected], ["12288", "16384"])
        self.assertEqual(rows, original)
        self.assertEqual(selected[0]["messages"], rows[1]["messages"])
        self.assertEqual(selected[1]["tools"], rows[2]["tools"])
        self.assertEqual(report["counts"]["too_short"], 1)
        self.assertEqual(report["counts"]["too_long"], 1)
        self.assertFalse((self.output / "tokens.jsonl").exists())

    def test_source_render_contains_every_turn_tools_and_history_reasoning(self):
        tokenizer = Tokenizer()
        self.run_filter([source()], tokenizer)
        self.assertEqual(len(tokenizer.calls), 1)
        messages, options = tokenizer.calls[0]
        self.assertEqual(len(messages), 5)
        self.assertEqual(messages[2]["reasoning"], "Original reasoning")
        self.assertEqual(messages[3]["content"], "Tool observation")
        self.assertFalse(options["drop_thinking"])
        self.assertFalse(options["add_generation_prompt"])
        self.assertEqual(options["tools"], source()["tools"])

    def test_response_growth_and_shortening_rechecked_with_new_only_loss_mask(self):
        rows = [resampled(n, str(n)) for n in (12000, 15000, 17000)]
        report, selected = self.run_filter(rows, stage="resampled")
        self.assertEqual([row["id"] for row in selected], ["15000"])
        self.assertEqual(report["counts"]["too_short"], 1)
        self.assertEqual(report["counts"]["too_long"], 1)
        encoded = json.loads((self.output / "tokens.jsonl").read_text())
        self.assertEqual(encoded["seq_len"], 15000)
        self.assertEqual(encoded["loss_mask"][:100], [0] * 100)
        self.assertEqual(encoded["loss_mask"][100:], [1] * 14900)

    def test_prepared_ultradata_is_accepted_by_existing_loss_aware_runner(self):
        row = source()
        row["messages"][2]["loss"] = False
        _, selected = self.run_filter([row], source_format="ultradata")
        audit = selected[0]["metadata"]["ultradata_v4f"]
        self.assertEqual(audit["target_indices"], [4])
        self.assertTrue(audit["adapter_sha256"])
        checkpoint = UltraDataCheckpoint(self.root / "check.sqlite3", {})
        try:
            checkpoint.ingest(self.output / "selected.jsonl", limit=None)
            indices = checkpoint.db.execute(
                "SELECT assistant_index FROM prefix_samples"
            ).fetchall()
            self.assertEqual(indices, [(4,)])
        finally:
            checkpoint.db.close()

    def test_duplicate_invalid_and_mismatched_thinking_are_rejected_before_network(
        self,
    ):
        bad = source(source_id="bad")
        bad["messages"][3]["tool_call_id"] = "missing-call"
        tokenizer = Tokenizer()
        report, _ = self.run_filter([bad, source(), source()], tokenizer)
        self.assertEqual(report["counts"]["invalid_rows"], 2)
        self.assertEqual(len(tokenizer.calls), 1)
        with self.assertRaisesRegex(filtering.InvalidRecordError, "discard reasoning"):
            filtering.prepare_row(source(), "native", stage="source", thinking=False)
        with self.assertRaisesRegex(filtering.InvalidRecordError, "Thinking mode"):
            filtering.prepare_row(
                resampled(), "native", stage="resampled", thinking=False
            )

    def test_wrong_stage_and_noncomplete_samples_cannot_masquerade_as_sources(self):
        with self.assertRaisesRegex(filtering.InvalidRecordError, "stage resampled"):
            filtering.prepare_row(resampled(), "native", stage="source", thinking=True)
        row = resampled()
        row["metadata"]["status"] = "length"
        with self.assertRaisesRegex(filtering.InvalidRecordError, "complete"):
            filtering.prepare_row(row, "native", stage="resampled", thinking=True)

    def test_malformed_metadata_is_a_source_rejection(self):
        row = source()
        row["metadata"] = ["invalid"]
        with self.assertRaisesRegex(filtering.InvalidRecordError, "metadata"):
            filtering.prepare_row(row, "ultradata", stage="source", thinking=True)
        row = resampled()
        row["metadata"]["request_parameters"] = None
        with self.assertRaisesRegex(filtering.InvalidRecordError, "parameters"):
            filtering.prepare_row(row, "native", stage="resampled", thinking=True)

    def test_backend_failure_is_fatal_even_with_skip_and_leaves_partial_files(self):
        self.write_rows([source()])
        with (
            patch.object(
                Tokenizer, "apply_chat_template", side_effect=ValueError("bad backend")
            ),
            self.assertRaisesRegex(ValueError, "bad backend"),
        ):
            filtering.filter_jsonl([self.input], self.output, Tokenizer())
        self.assertFalse((self.output / "selected.jsonl").exists())
        self.assertTrue((self.output / "selected.jsonl.partial").exists())

    def test_validation_does_not_overwrite_existing_output_or_accept_above_16k(self):
        self.write_rows([source()])
        marker = self.output / "existing.txt"
        marker.write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Output already exists"):
            filtering.execute(SimpleNamespace(input=[self.input], output=self.output))
        self.assertEqual(marker.read_text(), "keep")
        with self.assertRaisesRegex(ValueError, "16384"):
            filtering.filter_jsonl(
                [self.input], self.output, Tokenizer(), max_tokens=32768
            )

    def test_typed_dictionary_client_and_scoped_restoration(self):
        from speculators_dsv4 import preprocessing  # noqa: PLC0415

        original = preprocessing.TokenizationClient

        def connect(_args, _report):
            client = preprocessing.TokenizationClient("http://127.0.0.1:8000")
            self.assertEqual(
                client.post("/tokenize", cast_to=dict[str, int], body={}),
                {"count": 3},
            )
            return SimpleNamespace(tokenizer=Tokenizer())

        with (
            patch("speculators_dsv4.contract.inspect_checkpoint", return_value={}),
            patch.object(preprocessing, "connect_encoder", side_effect=connect),
            patch.object(preprocessing, "data_identity", return_value={}),
            patch.object(original, "request", return_value={"count": 3}),
        ):
            filtering.connect_target(SimpleNamespace(model_path="fixture"))
        self.assertIs(preprocessing.TokenizationClient, original)
        with (
            patch("speculators_dsv4.contract.inspect_checkpoint", return_value={}),
            patch.object(
                preprocessing, "connect_encoder", side_effect=ValueError("offline")
            ),
            self.assertRaisesRegex(ValueError, "offline"),
        ):
            filtering.connect_target(SimpleNamespace(model_path="fixture"))
        self.assertIs(preprocessing.TokenizationClient, original)

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "Requires datasets")
    def test_resampled_arrow_round_trip_and_training_validation(self):
        from datasets import load_from_disk  # noqa: PLC0415

        from speculators_dsv4.external_data import (  # noqa: PLC0415
            validate_external_arrow,
        )

        self.write_rows([resampled(12288)])
        output = self.root / "export"
        args = filtering.parse_args(
            [
                "--stage",
                "resampled",
                "--input",
                str(self.input),
                "--output",
                str(output),
                "--model-path",
                "fixture",
                "--dsv4-tokenizer-endpoint",
                "http://127.0.0.1:8000",
                "--dsv4-served-model-name",
                "fixture",
                "--dsv4-hs-manifest",
                "fixture.json",
            ]
        )
        with (
            patch.object(filtering, "connect_target", return_value=(Tokenizer(), {})),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(filtering.execute(args), 0)
        dataset = load_from_disk(str(output / "arrow"))
        self.assertEqual(dataset[0]["seq_len"], 12288)
        validate_external_arrow(output / "arrow", vocab_size=10)
        manifest = json.loads((output / "filter.json").read_text())
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(manifest["training"]["required_total_seq_len"], 16384)
        self.assertFalse(manifest["api_generation_token_ids_verified"])


if __name__ == "__main__":
    unittest.main()
