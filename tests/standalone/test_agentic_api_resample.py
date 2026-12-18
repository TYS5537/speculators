"""Agentic API contracts; local fixtures only, no model or paid API calls."""

# ruff: noqa: PT009, PT027 -- Runnable with stdlib unittest only.

import asyncio
import copy
import importlib.util
import io
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SCRIPTS = Path(__file__).parents[2] / "scripts" / "response_regeneration"
sys.path.insert(0, str(SCRIPTS))
import agentic_prefix as agentic  # noqa: E402
import api_resample as api  # noqa: E402
import encode_agentic_dsv4 as converter  # noqa: E402

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        },
    }
]


def call(call_id="original", q="old"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "lookup", "arguments": json.dumps({"q": q})},
    }


def source():
    return {
        "uuid": "conversation",
        "tools": copy.deepcopy(TOOLS),
        "messages": [
            {"role": "system", "content": "Use tools."},
            {"role": "user", "content": "Question"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [call()],
                "reasoning_content": "original thought",
            },
            {"role": "tool", "tool_call_id": "original", "content": "old result"},
            {"role": "assistant", "content": "old answer"},
        ],
    }


def response(calls=None, reason=None):
    return {
        "choices": [
            {
                "finish_reason": reason or ("tool_calls" if calls else "stop"),
                "message": {
                    "role": "assistant",
                    "content": None if calls else "new answer",
                    "tool_calls": calls,
                    "reasoning_content": "new thought",
                },
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


class Client:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.sent = []

    async def post(self, payload):
        self.sent.append(copy.deepcopy(payload))
        return next(self.responses)


class PrefixTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.input = self.root / "input.jsonl"
        self.output = self.root / "output.jsonl"
        self.parameters = {"model": "model", "thinking": {"type": "enabled"}}
        self.identity = {
            "source": {
                "dataset": "nemotron",
                "subset": "tool_calling",
                "revision": "pinned",
            },
            "input_sha256": "hash",
            "endpoint": "https://example.test/chat/completions",
            "request_parameters": self.parameters,
        }
        self.store = agentic.PrefixCheckpoint(
            self.root / "state.sqlite3", self.identity
        )
        self.addCleanup(self.store.db.close)

    def ingest(self, rows=None, limit=None):
        rows = rows if rows is not None else [source()]
        self.input.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        self.store.ingest(self.input, limit)

    def run_pool(self, responses, budget=None):
        client = Client(responses)
        scheduler = api.Scheduler(client, request_limit=budget)
        with redirect_stdout(io.StringIO()):
            asyncio.run(api.run_workers(self.store, scheduler, self.parameters, 1, 2))
        return client

    def export(self):
        stats = self.store.export(self.output, self.identity)
        return stats, [
            json.loads(line)
            for line in self.output.read_text(encoding="utf-8").splitlines()
        ]

    def test_v1_dict_arguments_result_and_missing_id(self):
        row = source()
        row["messages"][2]["tool_calls"][0]["function"]["arguments"] = {"q": "old"}
        row["messages"][3] = {"role": "tool", "content": {"value": 3}}
        _, messages, _, positions, _ = agentic.normalize_source(row)
        self.assertEqual(positions, [2, 4])
        self.assertEqual(
            json.loads(messages[2]["tool_calls"][0]["function"]["arguments"]),
            {"q": "old"},
        )
        self.assertEqual(messages[3]["tool_call_id"], "original")
        self.assertEqual(json.loads(messages[3]["content"]), {"value": 3})

    def test_v2_string_messages_schema_and_metadata_uuid(self):
        row = source()
        del row["uuid"]
        row["metadata"] = {"uuid": "nested-id"}
        row["messages"] = [json.dumps(message) for message in row["messages"]]
        row["tools"][0]["function"]["parameters"] = json.dumps(
            row["tools"][0]["function"]["parameters"]
        )
        row["tools"] = json.dumps(row["tools"])
        row["parallel_tool_calls"] = False
        source_id, _, tools, _, parallel = agentic.normalize_source(row)
        self.assertEqual(source_id, "nested-id")
        self.assertEqual(tools, TOOLS)
        self.assertFalse(parallel)

    def test_zero_id_precedes_uuid_and_detects_duplicates(self):
        row = {**source(), "id": 0}
        self.assertEqual(agentic.normalize_source(row)[0], "0")
        with self.assertRaisesRegex(ValueError, "Duplicate source ID"):
            self.ingest([row, {**row, "uuid": "other"}])
        self.assertEqual(self.store.counts(), {})

    def test_legacy_zero_id_resume_preserves_saved_samples(self):
        row = {**source(), "id": 0}
        self.ingest([row])
        # Simulate the old UUID fallback for numeric id=0.
        with self.store.db:
            self.store.db.execute("UPDATE prefix_sources SET id='conversation'")
            self.store.db.execute("UPDATE prefix_samples SET source_id='conversation'")
        self.run_pool([{**response(), "usage": "unavailable"}], budget=1)
        self.ingest([row])
        self.assertEqual(self.store.counts(), {"complete": 1, "pending": 1})
        stats, rows = self.export()
        self.assertEqual(stats["conversations"], 1)
        self.assertEqual(rows[0]["metadata"]["source"]["id"], "conversation")

    def test_new_calls_never_inherit_original_results_and_resume_per_position(self):
        self.ingest()
        first = self.run_pool([response([call("new", "changed")])], budget=1)
        self.assertEqual(len(first.sent), 1)
        stats, rows = self.export()
        self.assertEqual((stats["complete"], stats["pending"]), (1, 1))
        self.assertEqual(len(rows[0]["messages"]), 3)
        self.assertEqual(rows[0]["messages"][-1]["tool_calls"][0]["id"], "new")
        self.store.ingest(self.input, None)
        second = self.run_pool([response()])
        self.assertEqual(len(second.sent), 1)
        prefix = second.sent[0]["messages"]
        self.assertEqual(prefix[2]["tool_calls"][0], call())
        self.assertEqual(prefix[3]["content"], "old result")
        self.assertEqual(prefix[2]["reasoning_content"], "original thought")
        stats, rows = self.export()
        self.assertEqual(stats["complete"], 2)
        self.assertNotEqual(rows[0]["id"], rows[1]["id"])
        self.assertEqual(rows[1]["metadata"]["source"]["assistant_index"], 4)
        self.assertFalse(rows[1]["metadata"]["token_ids_verified"])
        self.assertEqual(self.run_pool([]).sent, [])

    def test_parallel_original_results_can_arrive_out_of_order(self):
        row = source()
        row["parallel_tool_calls"] = True
        row["messages"][2]["tool_calls"].append(call("second", "other"))
        row["messages"].insert(
            3, {"role": "tool", "tool_call_id": "second", "content": "second result"}
        )
        self.ingest([row])
        client = self.run_pool([response([call("a"), call("b")]), response()])
        self.assertTrue(client.sent[1]["parallel_tool_calls"])
        self.assertEqual(
            [
                m["tool_call_id"]
                for m in client.sent[1]["messages"]
                if m["role"] == "tool"
            ],
            ["second", "original"],
        )

    def test_ambiguous_parallel_results_and_missing_results_rejected(self):
        row = source()
        row["messages"][2]["tool_calls"].append(call("second"))
        with self.assertRaisesRegex(ValueError, "Missing tool results"):
            agentic.normalize_source(row)
        del row["messages"][3]["tool_call_id"]
        with self.assertRaisesRegex(ValueError, "unambiguous"):
            agentic.normalize_source(row)

    def test_orphan_duplicate_and_mismatched_name_results_rejected(self):
        for result in [
            {"role": "tool", "tool_call_id": "wrong", "content": "x"},
            {
                "role": "tool",
                "tool_call_id": "original",
                "name": "wrong",
                "content": "x",
            },
        ]:
            row = source()
            row["messages"][3] = result
            with self.assertRaises(ValueError):
                agentic.normalize_source(row)
        row = source()
        row["messages"].insert(4, copy.deepcopy(row["messages"][3]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            agentic.normalize_source(row)

    def test_tool_history_keeps_all_reasoning_plain_chat_drops_old_turns(self):
        row = source()
        row["messages"].extend(
            [
                {"role": "user", "content": "Next"},
                {"role": "assistant", "content": "last"},
            ]
        )
        _, messages, _, _, _ = agentic.normalize_source(row)
        same = agentic.request_prefix(messages, 4, thinking=True)
        later = agentic.request_prefix(messages, 6, thinking=True)
        disabled = agentic.request_prefix(messages, 4, thinking=False)
        tool_history = agentic.request_prefix(
            messages, 6, thinking=True, has_tools=True
        )
        self.assertIn("reasoning_content", same[2])
        self.assertNotIn("reasoning_content", later[2])
        self.assertNotIn("reasoning_content", disabled[2])
        self.assertIn("reasoning_content", tool_history[2])
        self.assertIn("reasoning_content", messages[2])

    def test_length_filter_invalid_are_saved_not_exported_or_retried(self):
        rows = [source(), source()]
        rows[1]["uuid"] = "second"
        self.ingest(rows)
        broken = response([call("bad")])
        broken["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = (
            '{"q":'
        )
        truncated = copy.deepcopy(broken)
        truncated["choices"][0]["finish_reason"] = "length"
        self.run_pool(
            [truncated, response(reason="content_filter"), broken, response()]
        )
        stats, exported = self.export()
        self.assertEqual(
            (stats["length"], stats["filtered"], stats["invalid"], stats["complete"]),
            (1, 1, 1, 1),
        )
        self.assertEqual(stats["length_generation_rate"], 0.25)
        self.assertEqual(len(exported), 1)
        self.assertEqual(self.run_pool([]).sent, [])
        self.assertEqual(
            json.loads(
                self.store.db.execute(
                    "SELECT response FROM prefix_samples WHERE status='length'"
                ).fetchone()[0]
            ),
            truncated,
        )

    def test_unknown_function_duplicate_call_id_and_empty_stop_invalid(self):
        unknown = call()
        unknown["function"]["name"] = "missing"
        for data in [
            response([unknown]),
            response([call(), call()]),
            response([call()], reason="stop"),
        ]:
            with self.assertRaises(ValueError):
                agentic.parse_response(data, TOOLS)

    def test_input_rollback_and_explicit_skip_count_selected_rows(self):
        bad = source()
        bad["tools"].append(
            {"type": "function", "function": {"name": "lookup", "parameters": {}}}
        )
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
            self.ingest([source(), bad])
        self.assertEqual(self.store.counts(), {})
        self.store.identity["invalid_source"] = "skip"
        self.ingest([bad, source()], limit=1)
        stats, _ = self.export()
        self.assertEqual(stats["rejected_source_conversations"], 1)
        self.assertEqual(stats["samples"], 0)
        rejected = json.loads(
            Path(str(self.output) + ".rejected.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(rejected["line"], 1)
        self.assertIn("duplicate", rejected["error"])

    def test_cli_prefix_mode_routes_through_shared_scheduler(self):
        self.ingest()
        arguments = [
            "--input",
            str(self.input),
            "--output",
            str(self.output),
            "--endpoint",
            "https://example.test/chat/completions",
            "--model",
            "test-model",
            "--concurrency",
            "2",
            "--thinking",
            "enabled",
            "--mode",
            "assistant-prefix",
            "--dataset-id",
            "v2",
            "--no-parallel-tool-calls",
        ]
        sent = []

        async def fake_api(args, checkpoint, parameters, api_key):
            client = Client([response([call("new")]), response()])
            scheduler = api.Scheduler(client)
            await api.run_workers(
                checkpoint, scheduler, parameters, args.concurrency, 2
            )
            sent.extend(client.sent)
            return {"requests_this_run": scheduler.requests}

        with (
            patch.dict("os.environ", {"ARK_API_KEY": "test"}),
            patch.object(api, "call_api", fake_api),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(api.execute(api.parse_args(arguments)), 0)
            self.assertEqual(
                api.execute(api.parse_args([*arguments, "--export-only"])), 0
            )
        self.assertEqual(len(sent), 2)
        self.assertFalse(sent[0]["parallel_tool_calls"])
        self.assertEqual(len(self.output.read_text(encoding="utf-8").splitlines()), 2)

    def test_account_alias_saved_separately_from_original_api_response(self):
        self.ingest()
        ordinal = next(self.store.pending_ids())
        data = response([call("new")])
        self.store.save_response(ordinal, api.AccountResponse(data, "second-account"))
        _, rows = self.export()
        self.assertEqual(rows[0]["metadata"]["account_id"], "second-account")
        self.assertEqual(rows[0]["metadata"]["response"], data)

    def test_old_checkpoint_adds_account_column_without_losing_saved_samples(self):
        path = self.root / "legacy.sqlite3"
        with sqlite3.connect(path) as database:
            database.execute(
                "CREATE TABLE prefix_samples (ordinal INTEGER PRIMARY KEY, "
                "source_id TEXT, assistant_index INTEGER, "
                "status TEXT DEFAULT 'pending', "
                "assistant TEXT, response TEXT, received_at TEXT, error TEXT, "
                "UNIQUE(source_id, assistant_index))"
            )
            database.execute(
                "INSERT INTO prefix_samples (source_id, assistant_index, status) "
                "VALUES ('old', 2, 'complete')"
            )
        database.close()
        store = agentic.PrefixCheckpoint(path, self.identity)
        try:
            self.assertEqual(
                store.db.execute(
                    "SELECT status, account_id FROM prefix_samples"
                ).fetchone(),
                ("complete", None),
            )
        finally:
            store.db.close()


class Tokenizer:
    eos_token_id = 9

    def __init__(self, *, drift=False, missing_eos=False):
        self.drift = drift
        self.missing_eos = missing_eos
        self.sent = []

    def apply_chat_template(self, messages, **options):
        self.sent.append((copy.deepcopy(messages), copy.deepcopy(options)))
        if options.get("add_generation_prompt", True):
            return [1, 2]
        return [0 if self.drift else 1, 2, 3, 8 if self.missing_eos else 9]


class ConversionTests(unittest.TestCase):
    def row(self, calls=None):
        row = source()
        row["id"] = "sample"
        row["messages"][-1] = agentic.parse_response(response(calls), TOOLS)[0]
        row["metadata"] = {
            "mode": "assistant-prefix",
            "status": "complete",
            "target_message_index": 4,
            "request_parameters": {"thinking": {"type": "enabled"}},
            "source": {"id": "conversation"},
        }
        return row

    def test_only_new_assistant_suffix_is_supervised_with_tools_and_reasoning(self):
        tokenizer = Tokenizer()
        encoded = converter.encode_sample(
            self.row([call("new")]), tokenizer, thinking=True, max_length=4
        )
        self.assertEqual(
            encoded,
            {"input_ids": [1, 2, 3, 9], "loss_mask": [0, 0, 1, 1], "seq_len": 4},
        )
        self.assertEqual(tokenizer.sent[0][1]["tools"], TOOLS)
        self.assertEqual(tokenizer.sent[0][0][2]["reasoning"], "original thought")
        self.assertNotIn("reasoning_content", tokenizer.sent[0][0][2])
        self.assertEqual(tokenizer.sent[1][0][-1]["tool_calls"][0]["id"], "new")

    def test_prefix_drift_and_missing_eos_fail_closed(self):
        for tokenizer in [Tokenizer(drift=True), Tokenizer(missing_eos=True)]:
            with self.assertRaises(ValueError):
                converter.encode_sample(
                    self.row(), tokenizer, thinking=True, max_length=100
                )

    def test_overlength_is_excluded_whole_never_truncated(self):
        self.assertIsNone(
            converter.encode_sample(
                self.row(), Tokenizer(), thinking=True, max_length=3
            )
        )

    def test_wrong_mode_status_target_and_thinking_are_rejected(self):
        for key, value in [
            ("mode", "text"),
            ("status", "length"),
            ("target_message_index", 2),
        ]:
            row = self.row()
            row["metadata"][key] = value
            with self.assertRaises(ValueError):
                converter.encode_sample(row, Tokenizer(), thinking=True, max_length=100)
        with self.assertRaisesRegex(ValueError, "[Tt]hinking mode"):
            converter.encode_sample(
                self.row(), Tokenizer(), thinking=False, max_length=100
            )

    def test_jsonl_conversion_preserves_sample_index_and_stats(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_path = root / "samples.jsonl"
            source_path.write_text(json.dumps(self.row()) + "\n", encoding="utf-8")
            stats = converter.convert_jsonl(
                source_path,
                root / "tokens.jsonl",
                root / "ids.jsonl",
                Tokenizer(),
                thinking=True,
                max_length=4,
            )
            self.assertEqual(stats["written_samples"], 1)
            self.assertEqual(stats["overlength_rate"], 0)
            self.assertEqual(
                json.loads((root / "ids.jsonl").read_text())["id"], "sample"
            )

    def test_missing_source_cannot_leave_unpaired_token_row(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            row = self.row()
            del row["metadata"]["source"]
            (root / "input").write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Input line 1"):
                converter.convert_jsonl(
                    root / "input",
                    root / "tokens",
                    root / "ids",
                    Tokenizer(),
                    thinking=True,
                    max_length=4,
                )
            self.assertEqual((root / "tokens").stat().st_size, 0)
            self.assertEqual((root / "ids").stat().st_size, 0)

    @unittest.skipUnless(
        importlib.util.find_spec("datasets"), "Requires datasets/pyarrow"
    )
    def test_arrow_round_trip_passes_training_external_data_validation(self):
        from datasets import load_from_disk  # noqa: PLC0415

        sys.path.insert(0, str(SCRIPTS.parents[1] / "src"))
        from speculators_dsv4.external_data import (  # noqa: PLC0415
            validate_external_arrow,
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_path = root / "samples.jsonl"
            output = root / "converted"
            source_path.write_text(json.dumps(self.row()) + "\n", encoding="utf-8")
            args = converter.parse_args(
                [
                    "--input",
                    str(source_path),
                    "--output",
                    str(output),
                    "--model-path",
                    str(root / "fake-checkpoint"),
                    "--dsv4-tokenizer-endpoint",
                    "http://127.0.0.1:8000",
                    "--dsv4-served-model-name",
                    "fake-target",
                    "--dsv4-hs-manifest",
                    str(root / "fake-manifest.json"),
                    "--thinking",
                    "enabled",
                    "--max-seq-length",
                    "4",
                ]
            )
            with (
                patch("speculators_dsv4.contract.inspect_checkpoint", return_value={}),
                patch(
                    "speculators_dsv4.preprocessing.connect_encoder",
                    return_value=SimpleNamespace(tokenizer=Tokenizer()),
                ),
                patch(
                    "speculators_dsv4.preprocessing.data_identity",
                    return_value={"test_identity": True},
                ),
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(converter.execute(args), 0)
            dataset = load_from_disk(str(output / "arrow"))
            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset[0]["loss_mask"], [0, 0, 1, 1])
            validate_external_arrow(output / "arrow", vocab_size=10)
            provenance = json.loads((output / "conversion.json").read_text())
            self.assertFalse(provenance["api_generation_token_ids_verified"])
            self.assertEqual(provenance["statistics"]["written_samples"], 1)
            self.assertFalse((output / "arrow" / "dspark_dsv4_data.json").exists())


if __name__ == "__main__":
    unittest.main()
