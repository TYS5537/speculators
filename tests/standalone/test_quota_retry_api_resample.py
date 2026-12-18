"""Timed quota recovery with accelerated delays and localhost-only HTTP."""

# ruff: noqa: PT009, PT027 -- Runnable with stdlib unittest only.

import asyncio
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
from unittest.mock import patch

if __package__:
    from .test_api_resample import FakeClient, regen, response
else:  # unittest discover -s tests/standalone
    from test_api_resample import FakeClient, regen, response


def limited():
    return regen.ApiRequestError(429, "QuotaExceeded", "test allowance used")


class QuotaRetryTests(unittest.TestCase):
    def test_repeated_limits_wait_each_time_and_keep_same_payload(self):
        times = []

        class TimedClient(FakeClient):
            async def post(self, payload):
                times.append(time.monotonic())
                return await super().post(payload)

        client = TimedClient([limited(), limited(), response()])
        pool = regen.AccountPoolScheduler([("only", client)], quota_retry_seconds=0.025)
        result = asyncio.run(pool.request({"messages": ["same prefix"]}))
        self.assertEqual(result.account_id, "only")
        self.assertEqual(pool.requests, 3)
        self.assertEqual(pool.epochs, [2])
        self.assertEqual(client.sent, [client.sent[0]] * 3)
        self.assertTrue(
            all(b - a >= 0.025 for a, b in zip(times, times[1:], strict=False))
        )
        self.assertEqual(pool.quota_wait_status(), {})

    def test_available_second_account_is_used_without_six_hour_wait(self):
        first, second = FakeClient([limited()]), FakeClient()
        pool = regen.AccountPoolScheduler(
            [("first", first), ("second", second)], quota_retry_seconds=21600
        )

        async def run():
            return await asyncio.wait_for(pool.request({}), 1)

        self.assertEqual(asyncio.run(run()).account_id, "second")
        self.assertEqual(pool.requests, 2)

    def test_retry_does_not_reset_request_budget(self):
        client = FakeClient([limited(), limited(), response()])
        pool = regen.AccountPoolScheduler(
            [("only", client)], quota_retry_seconds=0.01, request_limit=2
        )
        with self.assertRaisesRegex(regen.PauseRunError, "budget"):
            asyncio.run(pool.request({}))
        self.assertEqual(len(client.sent), 2)
        self.assertEqual(pool.requests, 2)

    def test_auth_error_does_not_enter_timed_retry(self):
        client = FakeClient([regen.ApiRequestError(401, "Unauthorized", "bad key")])
        pool = regen.AccountPoolScheduler([("only", client)], quota_retry_seconds=21600)
        with self.assertRaises(regen.PauseRunError):
            asyncio.run(pool.request({}))
        self.assertEqual(pool.quota_wait_status(), {})
        self.assertEqual(pool.requests, 1)

    def test_late_error_from_previous_cycle_does_not_reblock_account(self):
        pool = regen.AccountPoolScheduler(
            [("only", FakeClient())], quota_retry_seconds=21600
        )
        pool.retire_account(0, limited(), epoch=0)
        status = pool.quota_wait_status()
        self.assertGreater(status["quota_retry_seconds_remaining"], 21599)
        pool.retry_deadlines[0] = time.monotonic() - 1
        self.assertEqual(pool.availability_wait(), 0)
        pool.retire_account(0, limited(), epoch=0)
        self.assertEqual(pool.accounts[0]["status"], "available")
        pool.retire_account(0, limited(), epoch=1)
        self.assertEqual(pool.accounts[0]["status"], "limited")

    def test_live_countdown_and_stop_file_during_six_hour_wait(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, progress, stop = (
                root / "input.jsonl",
                root / "live.json",
                root / "stop",
            )
            source.write_text('{"prompt":"sample"}\n', encoding="utf-8")
            checkpoint = regen.Checkpoint(root / "state.sqlite3", {})
            self.addCleanup(checkpoint.db.close)
            checkpoint.ingest(source, None)
            client = FakeClient([limited(), response()])
            pool = regen.AccountPoolScheduler(
                [("only", client)], quota_retry_seconds=21600
            )

            async def run():
                worker = asyncio.create_task(
                    regen.run_workers(
                        checkpoint,
                        pool,
                        {},
                        1,
                        None,
                        progress_path=progress,
                        stop_file=stop,
                    )
                )
                try:
                    deadline = time.monotonic() + 7
                    snapshot = {}
                    while time.monotonic() < deadline:
                        await asyncio.sleep(0.05)
                        if progress.exists():
                            snapshot = json.loads(progress.read_text(encoding="utf-8"))
                            if snapshot["state"] == "waiting_quota":
                                break
                    self.assertEqual(snapshot.get("state"), "waiting_quota")
                    self.assertGreater(snapshot["quota_retry_seconds_remaining"], 21580)
                    self.assertIsNone(snapshot["eta_seconds"])
                    stop.touch()
                    await asyncio.wait_for(worker, 3)
                finally:
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)

            with redirect_stdout(io.StringIO()):
                asyncio.run(run())
            self.assertEqual(len(client.sent), 1)
            self.assertIn("Stopped by user", pool.reason)
            self.assertEqual(checkpoint.counts(), {"pending": 1})
            checkpoint.db.close()

    def test_runtime_cap_interrupts_quota_wait(self):
        class EmptyCheckpoint:
            mode = "assistant-prefix"

            def counts(self):
                return {"pending": 1}

            def pending_ids(self):
                return [1]

            def payload(self, *_args):
                return {}

            def save_response(self, *_args):
                raise AssertionError("quota request should not complete")

        client = FakeClient([limited()])
        pool = regen.AccountPoolScheduler([("only", client)], quota_retry_seconds=21600)
        with redirect_stdout(io.StringIO()):
            asyncio.run(regen.run_workers(EmptyCheckpoint(), pool, {}, 1, 0.02))
        self.assertIn("runtime limit", pool.reason)
        self.assertEqual(pool.requests, 1)

    @unittest.skipUnless(importlib.util.find_spec("aiohttp"), "requires aiohttp")
    def test_single_key_cli_recovers_and_resumes_without_duplicate_generation(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append(
                    json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                )
                body = (
                    {"error": {"code": "QuotaExceeded", "message": "limited"}}
                    if len(requests) == 1
                    else response()
                )
                self.send_response(429 if len(requests) == 1 else 200)
                encoded = json.dumps(body).encode()
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, *_args):
                return None

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                source, output = root / "input.jsonl", root / "result.jsonl"
                source.write_text('{"prompt":"Question"}\n', encoding="utf-8")
                args = regen.parse_args(
                    [
                        "--input",
                        str(source),
                        "--output",
                        str(output),
                        "--endpoint",
                        f"http://127.0.0.1:{server.server_port}/chat/completions",
                        "--model",
                        "test-only",
                        "--thinking",
                        "enabled",
                        "--concurrency",
                        "1",
                        "--api-key-env",
                        "TEST_QUOTA_RETRY_KEY",
                        "--quota-retry-hours",
                        "0.00001",
                        "--max-requests",
                        "3",
                    ]
                )
                with (
                    patch.dict(os.environ, {"TEST_QUOTA_RETRY_KEY": "fake-key"}),
                    redirect_stdout(io.StringIO()),
                ):
                    self.assertEqual(regen.execute(args), 0)
                    stats = json.loads(
                        Path(str(output) + ".stats.json").read_text(encoding="utf-8")
                    )
                    self.assertEqual(stats["requests_this_run"], 2)
                    self.assertEqual(stats["complete"], 1)
                    self.assertEqual(regen.execute(args), 0)
                self.assertEqual(len(requests), 2)
                self.assertEqual(requests[0], requests[1])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
