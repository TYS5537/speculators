"""UltraData preparation and resampling contracts; no network/model calls."""

# ruff: noqa: PT009, PT027 -- Runnable with stdlib unittest only.

import copy
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).parents[2] / "scripts" / "response_regeneration"
sys.path.insert(0, str(SCRIPTS))
import agentic_prefix as agentic  # noqa: E402
import api_resample as api  # noqa: E402
import prepare_ultradata as prep  # noqa: E402
import ultradata_api_resample as runner  # noqa: E402


def tool(name):
    return {
        "type": "function",
        "function": {"name": name, "parameters": {"type": "object"}},
    }


def call(name="lookup", call_id=None):
    value = {
        "type": "function",
        "function": {"name": name, "arguments": {"query": "original"}},
    }
    if call_id:
        value["id"] = call_id
    return value


def fixture():
    return {
        "uuid": "sample-1",
        "tools": [tool("lookup"), tool("read_file")],
        "messages": [
            {
                "role": "system",
                "content": prep.CODEX_IDENTITY
                + "\n\nKeep /app and all task rules.\n# Tools\n\n"
                + prep.XML_GUIDANCE,
            },
            {"role": "assistant", "content": "Hello!", "loss": False},
            {"role": "user", "content": "Use lookup, then explain."},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Original thought",
                "tool_calls": [call()],
                "loss": False,
            },
            {"role": "tool", "content": "original result"},
            {"role": "assistant", "content": "old answer", "loss": True},
        ],
    }


def response(content="new answer", reason="stop"):
    return {
        "choices": [
            {
                "finish_reason": reason,
                "message": {"role": "assistant", "content": content},
            }
        ]
    }


class PreparationTests(unittest.TestCase):
    def test_neutral_identity_protocol_task_and_source_preservation(self):
        raw = fixture()
        untouched = copy.deepcopy(raw)
        adapted = prep.adapt_source(raw)
        self.assertEqual(raw, untouched)
        self.assertTrue(
            adapted["messages"][0]["content"].startswith(prep.NEUTRAL_IDENTITY)
        )
        self.assertIn(
            "Keep /app and all task rules.", adapted["messages"][0]["content"]
        )
        self.assertIn("structured tool_calls", adapted["messages"][0]["content"])
        self.assertNotIn("<function", adapted["messages"][0]["content"])
        self.assertEqual(
            adapted["metadata"][prep.META_KEY]["original_message_indices"],
            [0, 2, 3, 4, 5],
        )
        self.assertEqual(adapted["metadata"][prep.META_KEY]["target_indices"], [4])
        self.assertFalse(adapted["messages"][2]["loss"])
        self.assertEqual(adapted["messages"][3]["tool_call_id"], "source_3_0")

    def test_exact_rewrite_preserves_other_framework_and_quoted_identity(self):
        for text in [
            "You are running inside OpenClaw.",
            "Document says: " + prep.CODEX_IDENTITY,
        ]:
            self.assertEqual(prep.adapt_system(text, Counter()), text)
        adapted = prep.adapt_system(prep.XML_GUIDANCE.replace("\n", "\r\n"), Counter())
        self.assertEqual(adapted, prep.API_GUIDANCE)
        with self.assertRaisesRegex(ValueError, "Unrecognized XML"):
            prep.adapt_system(
                "When calling a function, return an XML object within <function>.",
                Counter(),
            )

    def test_loss_types_and_non_masked_opening_rejected(self):
        for loss in [0, "false", None]:
            raw = fixture()
            raw["messages"][3]["loss"] = loss
            with self.assertRaisesRegex(ValueError, "loss must be boolean"):
                prep.adapt_source(raw)
        raw = fixture()
        raw["messages"][1]["loss"] = True
        with self.assertRaisesRegex(ValueError, "opening greetings"):
            prep.adapt_source(raw)

    def test_name_headers_recover_out_of_order_unique_parallel_calls(self):
        raw = fixture()
        raw["messages"][3]["tool_calls"].append(call("read_file"))
        raw["messages"][4:5] = [
            {"role": "tool", "content": "Execution output of [read_file]:\nfile text"},
            {"role": "tool", "content": "Execution output of [lookup]:\nanswer"},
        ]
        adapted = prep.adapt_source(raw)
        self.assertEqual(
            [m["tool_call_id"] for m in adapted["messages"] if m["role"] == "tool"],
            ["source_3_1", "source_3_0"],
        )

    def test_same_name_parallel_returns_never_paired_by_position(self):
        raw = fixture()
        raw["messages"][3]["tool_calls"].append(call())
        raw["messages"][4:5] = [
            {"role": "tool", "content": "Execution output of [lookup]:\none"},
            {"role": "tool", "content": "Execution output of [lookup]:\ntwo"},
        ]
        with self.assertRaisesRegex(ValueError, "unambiguous"):
            prep.adapt_source(raw)

    def test_ids_take_precedence_and_conflicting_headers_fail(self):
        raw = fixture()
        raw["messages"][3]["tool_calls"] = [call(call_id="x"), call(call_id="y")]
        raw["messages"][4:5] = [
            {"role": "tool", "tool_call_id": "y", "content": "second"},
            {"role": "tool", "tool_call_id": "x", "content": "first"},
        ]
        adapted = prep.adapt_source(raw)
        self.assertEqual(adapted["messages"][3]["tool_call_id"], "y")
        raw["messages"][4]["content"] = "Execution output of [read_file]:\nwrong"
        with self.assertRaisesRegex(ValueError, "disagrees"):
            prep.adapt_source(raw)

    def test_missing_intermediate_results_and_all_masked_rejected(self):
        raw = fixture()
        del raw["messages"][4]
        with self.assertRaisesRegex(ValueError, "Missing tool results"):
            prep.adapt_source(raw)
        raw = fixture()
        raw["messages"][-1]["loss"] = False
        with self.assertRaisesRegex(ValueError, "No unmasked"):
            prep.adapt_source(raw)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "original.jsonl"
        self.prepared = self.root / "prepared.jsonl"
        self.source.write_text(json.dumps(fixture()) + "\n", encoding="utf-8")
        self.report = prep.prepare([self.source], self.prepared)
        self.parameters = {"model": "test-only", "thinking": {"type": "enabled"}}
        self.identity = {
            "source": {"dataset": "ultradata"},
            "request_parameters": self.parameters,
            "invalid_source": "error",
        }

    def checkpoint(self):
        checkpoint = runner.UltraDataCheckpoint(
            self.root / "checkpoint.sqlite3", copy.deepcopy(self.identity)
        )
        self.addCleanup(checkpoint.db.close)
        return checkpoint

    def test_masked_history_present_but_only_unmasked_position_is_requested(self):
        checkpoint = self.checkpoint()
        checkpoint.ingest(self.prepared, None)
        pending = list(checkpoint.pending_ids())
        self.assertEqual(len(pending), 1)
        payload = checkpoint.payload(pending[0], self.parameters)
        self.assertEqual(
            [m["role"] for m in payload["messages"]],
            ["system", "user", "assistant", "tool"],
        )
        self.assertEqual(payload["messages"][-1]["content"], "original result")
        self.assertEqual(
            payload["messages"][-2]["reasoning_content"], "Original thought"
        )
        self.assertTrue(all("loss" not in m for m in payload["messages"]))
        checkpoint.save_response(pending[0], response())
        checkpoint.ingest(self.prepared, None)
        self.assertEqual(checkpoint.counts(), {"complete": 1})
        self.assertEqual(list(checkpoint.pending_ids()), [])

    def test_xml_call_and_malformed_response_excluded(self):
        checkpoint = self.checkpoint()
        checkpoint.ingest(self.prepared, None)
        ordinal = next(checkpoint.pending_ids())
        statements = []
        checkpoint.db.set_trace_callback(statements.append)
        checkpoint.save_response(
            ordinal,
            response(
                '<function name="lookup"><param name="query">x</param></function>'
            ),
        )
        self.assertEqual(checkpoint.counts(), {"invalid": 1})
        self.assertEqual(sum(s.upper() == "COMMIT" for s in statements), 1)
        stored = checkpoint.db.execute(
            "SELECT assistant, response FROM prefix_samples WHERE ordinal=?", (ordinal,)
        ).fetchone()
        self.assertIsNone(json.loads(stored[0]))
        self.assertIn(
            "<function", json.loads(stored[1])["choices"][0]["message"]["content"]
        )
        checkpoint.save_response(ordinal, {"choices": ["malformed"]})
        self.assertEqual(checkpoint.counts(), {"invalid": 1})
        checkpoint.save_response(ordinal, response("<xml>legitimate document</xml>"))
        self.assertEqual(checkpoint.counts(), {"complete": 1})

    def test_reject_duplicate_shard_ids_and_refuse_overwrite(self):
        other = self.root / "other.jsonl"
        other.write_bytes(self.source.read_bytes())
        report = prep.prepare([self.source, other], self.root / "deduplicated.jsonl")
        self.assertEqual(report["counts"]["accepted_rows"], 1)
        self.assertEqual(report["counts"]["rejected_rows"], 1)
        before = self.prepared.read_bytes()
        with self.assertRaisesRegex(ValueError, "new output"):
            prep.prepare([self.source], self.prepared)
        self.assertEqual(self.prepared.read_bytes(), before)

    def test_raw_input_and_changed_adapter_fail_before_api(self):
        raw = fixture()
        del raw["messages"][1]
        self.source.write_text(json.dumps(raw) + "\n", encoding="utf-8")
        checkpoint = self.checkpoint()
        with self.assertRaisesRegex(ValueError, "prepare_ultradata"):
            checkpoint.ingest(self.source, None)
        with self.assertRaisesRegex(ValueError, "differ"):
            runner.UltraDataCheckpoint(
                self.root / "checkpoint.sqlite3", {**self.identity, "different": True}
            )

    def test_export_only_entrypoint_restores_original_client_and_saves_provenance(self):
        args = api.parse_args(
            [
                "--mode",
                "assistant-prefix",
                "--input",
                str(self.prepared),
                "--output",
                str(self.root / "resampled.jsonl"),
                "--endpoint",
                "https://example.com/v1/chat/completions",
                "--model",
                "test-only",
                "--concurrency",
                "24",
                "--thinking",
                "enabled",
                "--export-only",
            ]
        )
        original = agentic.PrefixCheckpoint
        with (
            patch.object(
                api, "call_api", side_effect=AssertionError("Must not call API")
            ),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(runner.execute(args), 0)
        self.assertIs(agentic.PrefixCheckpoint, original)
        stats = json.loads((self.root / "resampled.jsonl.stats.json").read_text())
        self.assertEqual(stats["pending"], 1)
        self.assertEqual(
            stats["ultradata_preparation"]["masked_assistant_positions"], 1
        )
        record = json.loads((self.root / "resampled.jsonl.runs.jsonl").read_text())
        self.assertEqual(record["identity"]["ultradata_adapter"]["policy"], prep.POLICY)
        args.input = self.source
        with self.assertRaises(ValueError), redirect_stdout(io.StringIO()):
            runner.execute(args)
        self.assertIs(agentic.PrefixCheckpoint, original)


if __name__ == "__main__":
    unittest.main()
