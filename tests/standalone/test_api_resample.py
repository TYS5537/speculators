"""Remote regeneration contracts; stdlib only, no paid API or model calls.

Run with: python -m unittest discover -s tests/standalone -p test_api_resample.py
"""

# ruff: noqa: PT009, PT027 -- Runnable with stdlib unittest only.

import asyncio
import copy
import importlib.util
import io
import json
import os
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SCRIPT = Path(__file__).parents[2] / "scripts/response_regeneration/api_resample.py"
SPEC = importlib.util.spec_from_file_location("api_resample", SCRIPT)
regen = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(regen)


def response(content="new answer", reason="stop", reasoning=None):
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return {
        "id": "request-id",
        "model": "test-pinned-model",
        "choices": [{"message": message, "finish_reason": reason}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


class FakeClient:
    def __init__(self, results=None, delay=0):
        self.results = iter(results) if results is not None else None
        self.delay = delay
        self.sent = []
        self.active = 0
        self.peak = 0

    async def post(self, payload):
        self.sent.append(copy.deepcopy(payload))
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(self.delay)
            result = next(self.results) if self.results is not None else response()
            if isinstance(result, Exception):
                raise result
            return result
        finally:
            self.active -= 1


class RegenerationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.input = self.root / "prompts.jsonl"
        self.output = self.root / "result.jsonl"
        self.parameters = {
            "model": "test-pinned-model",
            "stream": False,
            "thinking": {"type": "enabled"},
            "max_completion_tokens": 100,
        }
        self.identity = {
            "endpoint": "https://example.test/chat/completions",
            "request_parameters": self.parameters,
        }
        self.store = regen.Checkpoint(self.root / "state.sqlite3", self.identity)
        self.addCleanup(self.store.db.close)

    def ingest(self, rows):
        self.input.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        self.store.ingest(self.input, None)

    def run_pool(self, client, concurrency=1, seconds=2, **options):
        scheduler = regen.Scheduler(client, **options)
        with redirect_stdout(io.StringIO()):
            asyncio.run(
                regen.run_workers(
                    self.store,
                    scheduler,
                    self.parameters,
                    concurrency,
                    seconds,
                )
            )
        return scheduler

    def export(self):
        summary = self.store.export(self.output, self.identity)
        rows = [
            json.loads(line)
            for line in self.output.read_text(encoding="utf-8").splitlines()
        ]
        return summary, rows

    def test_parallelism_and_global_budget_include_all_workers(self):
        self.ingest([{"id": i, "prompt": f"Question {i}"} for i in range(12)])
        client = FakeClient(delay=0.01)
        scheduler = self.run_pool(client, concurrency=3, request_limit=5)
        self.assertEqual(scheduler.requests, 5)
        self.assertEqual(len(client.sent), 5)
        self.assertEqual(client.peak, 3)
        self.assertEqual(client.active, 0)
        summary, rows = self.export()
        self.assertEqual(len(rows), 5)
        self.assertEqual(summary["pending"], 7)

    def test_resume_keeps_paid_turn_and_regenerated_history(self):
        self.ingest(
            [
                {
                    "id": "a",
                    "messages": [
                        {"role": "system", "content": "System"},
                        {"role": "user", "content": "First"},
                        {"role": "assistant", "content": "old answer"},
                        {"role": "user", "content": "Second"},
                    ],
                }
            ]
        )
        first = FakeClient([response("fresh first", reasoning="saved reasoning")])
        self.run_pool(first, request_limit=1)
        self.assertEqual(self.export()[1], [])
        second = FakeClient([response("fresh second")])
        self.run_pool(second)
        self.assertEqual(len(second.sent), 1)
        history = second.sent[0]["messages"]
        self.assertEqual(history[-2], {"role": "assistant", "content": "fresh first"})
        self.assertEqual(history[-1]["content"], "Second")
        summary, rows = self.export()
        self.assertEqual(summary["generations"], 2)
        self.assertEqual(rows[0]["messages"][2]["reasoning_content"], "saved reasoning")
        self.assertFalse(rows[0]["metadata"]["token_ids_verified"])
        third = FakeClient()
        self.run_pool(third)
        self.assertEqual(third.sent, [])
        self.assertEqual(self.export()[1], rows)

    def test_length_stops_conversation_and_counts_generations(self):
        self.ingest(
            [
                {
                    "id": "a",
                    "messages": [
                        {"role": "user", "content": "First"},
                        {"role": "assistant", "content": "old"},
                        {"role": "user", "content": "Second"},
                    ],
                }
            ]
        )
        client = FakeClient([response("partial", "length")])
        self.run_pool(client)
        summary, rows = self.export()
        self.assertEqual(len(client.sent), 1)
        self.assertEqual(summary["length_generation_rate"], 1.0)
        self.assertEqual(summary["completion_tokens"], 5)
        self.assertEqual(rows[0]["metadata"]["status"], "length")

    def test_usage_metadata_cannot_block_an_export_or_resume(self):
        self.ingest([{"id": i, "prompt": "Question"} for i in range(2)])
        self.run_pool(
            FakeClient(
                [
                    {
                        **response(),
                        "usage": {"prompt_tokens": None, "completion_tokens": 7},
                    },
                    {**response(), "usage": "unavailable"},
                ]
            )
        )
        stats, rows = self.export()
        self.assertEqual((stats["prompt_tokens"], stats["completion_tokens"]), (0, 7))
        self.assertEqual(len(rows), 2)
        self.assertEqual(self.run_pool(FakeClient()).requests, 0)
        self.assertEqual(self.export()[1], rows)

    def test_export_only_preserves_existing_data_without_a_valid_checkpoint(self):
        self.input.write_text('{"prompt":"Question"}\n', encoding="utf-8")
        self.output.write_text("preserve", encoding="utf-8")
        args = regen.parse_args(
            [
                "--input",
                str(self.input),
                "--output",
                str(self.output),
                "--endpoint",
                self.identity["endpoint"],
                "--model",
                "test",
                "--concurrency",
                "1",
                "--thinking",
                "enabled",
                "--export-only",
            ]
        )
        state = Path(str(self.output) + ".sqlite3")
        state.touch()
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            regen.execute(args)
        self.assertEqual(self.output.read_text(), "preserve")
        self.assertEqual(state.stat().st_size, 0)
        # A valid but empty DB must not wipe an existing nonempty export either.
        regen.Checkpoint(state, self.identity).db.close()
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            regen.execute(args)
        self.assertEqual(self.output.read_text(), "preserve")

    def test_filter_is_checkpointed_but_not_exported_as_training_data(self):
        self.ingest([{"prompt": "Question"}])
        self.run_pool(FakeClient([response(None, "content_filter")]))
        summary, rows = self.export()
        self.assertEqual(summary["filtered"], 1)
        self.assertEqual(summary["generations"], 1)
        self.assertEqual(rows, [])
        self.assertEqual(self.store.pending_ids(), [])

    def test_quota_and_auth_stop_without_retrying(self):
        self.ingest([{"prompt": "Question"}])
        for status, code in [
            (429, "QuotaExceeded"),
            (429, "SetLimitExceeded"),
            (401, "AuthenticationError"),
            (403, "AccessDenied"),
        ]:
            with self.subTest(status=status, code=code):
                client = FakeClient(
                    [regen.ApiRequestError(status, code, "reset at server time")]
                )
                scheduler = self.run_pool(client)
                self.assertEqual(scheduler.requests, 1)
                self.assertIn(code, scheduler.reason)
                self.assertEqual(self.export()[0]["pending"], 1)

    def test_transient_retry_obeys_retry_after_and_counts_budget(self):
        self.ingest([{"prompt": "Question"}])
        client = FakeClient(
            [
                regen.ApiRequestError(429, "InflightBatchsizeExceeded", "busy", 0.03),
                response(),
            ]
        )
        started = time.monotonic()
        scheduler = self.run_pool(client)
        self.assertGreaterEqual(time.monotonic() - started, 0.025)
        self.assertEqual(scheduler.requests, 2)
        self.assertEqual(self.export()[0]["complete"], 1)

    def test_retry_budget_stops_persistent_429(self):
        self.ingest([{"prompt": "Question"}])
        errors = [regen.ApiRequestError(429, "AccountRateLimitExceeded", "busy", 0)] * 2
        scheduler = self.run_pool(FakeClient(errors), retries=1)
        self.assertEqual(scheduler.requests, 2)
        self.assertIsNotNone(scheduler.reason)
        self.assertEqual(self.export()[0]["pending"], 1)

    def test_runtime_deadline_cancels_inflight_and_preserves_pending(self):
        self.ingest([{"id": i, "prompt": "Question"} for i in range(4)])
        client = FakeClient(delay=60)
        started = time.monotonic()
        scheduler = self.run_pool(client, concurrency=2, seconds=0.03)
        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual(client.active, 0)
        self.assertEqual(len(client.sent), 2)
        self.assertIn("runtime", scheduler.reason)
        self.assertEqual(self.export()[0]["pending"], 4)
        self.run_pool(FakeClient())
        self.assertEqual(self.export()[0]["complete"], 4)

    def test_config_change_rejected_before_resume(self):
        identity = {**self.identity, "endpoint": "https://other.test/chat/completions"}
        with self.assertRaisesRegex(ValueError, "differ"):
            regen.Checkpoint(self.root / "state.sqlite3", identity)

    def test_bad_input_is_transactional(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.ingest(
                [{"id": "a", "prompt": "first"}, {"id": "a", "prompt": "second"}]
            )
        self.assertEqual(self.store.pending_ids(), [])

    def test_sources_with_tools_or_images_are_rejected(self):
        for row in [
            {"prompt": "x", "tools": [{"type": "function"}]},
            {"messages": [{"role": "tool", "content": "result"}]},
            {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
        ]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                regen.source_turns(row)

    def test_sharegpt_and_prompt_schemas(self):
        self.assertEqual(
            regen.source_turns(
                {
                    "conversations": [
                        {"from": "human", "value": "Question"},
                        {"from": "gpt", "value": "discard"},
                    ]
                }
            ),
            [{"role": "user", "content": "Question"}],
        )
        self.assertEqual(
            regen.source_turns({"prompt": "Question"}),
            [{"role": "user", "content": "Question"}],
        )

    def test_unexpected_tool_or_malformed_response_remains_pending(self):
        self.ingest([{"prompt": "Question"}])
        for data in [
            {"choices": [{}]},
            {"choices": [None]},
            response("", "tool_calls"),
            response("", "stop"),
        ]:
            with self.subTest(data=data):
                scheduler = self.run_pool(FakeClient([data]))
                self.assertIsNotNone(scheduler.reason)
                self.assertEqual(self.export()[0]["pending"], 1)

    def test_lock_prevents_two_writers_and_releases(self):
        path = self.root / "run.lock"
        with (
            regen.output_lock(path),
            self.assertRaises(OSError),
            regen.output_lock(path),
        ):
            self.fail("Second writer acquired lock")
        with regen.output_lock(path):
            self.assertTrue(path.exists())

    def test_retry_after_date_and_invalid_values(self):
        self.assertEqual(regen.retry_after_seconds("3"), 3)
        self.assertEqual(regen.retry_after_seconds("-1"), 0)
        self.assertEqual(regen.retry_after_seconds("Wed, 01 Jan 2020 00:00:00 GMT"), 0)
        for value in [None, "not-a-date", "nan", "inf"]:
            self.assertIsNone(regen.retry_after_seconds(value))

    def test_http_auth_not_redirected_or_exposed_in_error(self):
        fake_key = "test-secret"

        class FakeResponse:
            status = 401
            headers = {}

            async def text(self):
                return json.dumps(
                    {"error": {"code": "AuthenticationError", "message": fake_key}}
                )

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                return None

        test_case = self

        class FakeSession:
            def post(self, _url, **kwargs):
                test_case.assertFalse(kwargs["allow_redirects"])
                return FakeResponse()

        aiohttp_stub = SimpleNamespace(
            ClientTimeout=lambda **kwargs: kwargs, ClientError=OSError
        )
        client = regen.HttpClient(
            FakeSession(), self.identity["endpoint"], 30, fake_key
        )
        with (
            patch.dict("sys.modules", {"aiohttp": aiohttp_stub}),
            self.assertRaises(regen.ApiRequestError) as caught,
        ):
            asyncio.run(client.post({}))
        self.assertNotIn(fake_key, str(caught.exception))
        self.assertIn("<redacted>", str(caught.exception))

    @unittest.skipUnless(importlib.util.find_spec("aiohttp"), "requires aiohttp")
    def test_real_http_entry_retry_checkpoint_resume_and_secret_free_artifacts(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                requests.append((dict(self.headers), payload))
                if len(requests) == 1:
                    body = {
                        "error": {
                            "code": "InflightBatchsizeExceeded",
                            "message": "busy",
                        }
                    }
                    self.send_response(429)
                    self.send_header("Retry-After", "0")
                else:
                    body = response(f"answer-{len(requests)}", reasoning="reasoning")
                    self.send_response(200)
                encoded = json.dumps(body).encode()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        try:
            self.input.write_text(
                json.dumps(
                    {
                        "id": "a",
                        "messages": [
                            {"role": "user", "content": "first"},
                            {"role": "assistant", "content": "old"},
                            {"role": "user", "content": "second"},
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            arguments = [
                "--input",
                str(self.input),
                "--output",
                str(self.output),
                "--endpoint",
                f"http://127.0.0.1:{server.server_port}/chat/completions",
                "--model",
                "test-pinned-model",
                "--concurrency",
                "2",
                "--thinking",
                "enabled",
                "--temperature",
                "0",
                "--top-p",
                "1",
                "--max-requests",
                "2",
                "--request-timeout",
                "2",
            ]
            with (
                patch.dict(os.environ, {"ARK_API_KEY": "fake-api-secret"}),
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(regen.execute(regen.parse_args(arguments)), 2)
                self.assertEqual(self.output.read_text(encoding="utf-8"), "")
                self.assertEqual(regen.execute(regen.parse_args(arguments)), 0)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    regen.execute(regen.parse_args([*arguments, "--export-only"])), 0
                )
            self.assertEqual(len(requests), 3)
            self.assertEqual(requests[0][0]["Authorization"], "Bearer fake-api-secret")
            self.assertNotIn("return_token_ids", requests[0][1])
            self.assertNotIn("max_tokens", requests[0][1])
            for _, payload in requests:
                self.assertEqual(payload["temperature"], 0)
                self.assertEqual(payload["top_p"], 1)
                self.assertNotIn("top_k", payload)
                self.assertNotIn("seed", payload)
            self.assertEqual(requests[-1][1]["messages"][-2]["content"], "answer-2")
            rows = [
                json.loads(line)
                for line in self.output.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["messages"][-1]["content"], "answer-3")
            self.assertEqual(rows[0]["metadata"]["request_parameters"]["top_p"], 1)
            with self.assertRaisesRegex(ValueError, "parameters differ"):
                regen.execute(
                    regen.parse_args([*arguments, "--top-p", "0.95", "--export-only"])
                )
            for suffix in ("", ".runs.jsonl", ".stats.json"):
                self.assertNotIn(
                    "fake-api-secret",
                    Path(str(self.output) + suffix).read_text(encoding="utf-8"),
                )
        finally:
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
