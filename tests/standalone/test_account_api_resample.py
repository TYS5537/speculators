"""Account failover contracts; fake accounts and localhost HTTP only."""

# ruff: noqa: PT009, PT027 -- Runnable with stdlib unittest only.

import asyncio
import importlib.util
import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from .test_api_resample import FakeClient, regen, response
else:  # unittest discover -s tests/standalone
    from test_api_resample import FakeClient, regen, response


class AccountPoolTests(unittest.TestCase):
    def test_quota_and_429_switch_without_reusing_limited_account(self):
        for status, code in [
            (429, "RateLimitExceeded"),
            (403, "QuotaExceeded"),
            (429, "SetLimitExceeded"),
        ]:
            with self.subTest(code=code):
                first = FakeClient(
                    [regen.ApiRequestError(status, code, "limit", 18000)]
                )
                second = FakeClient([response("answer"), response("next")])
                scheduler = regen.AccountPoolScheduler(
                    [("a", first), ("b", second)], retries=0
                )

                async def run(selected):
                    result = await selected.request({"messages": ["same prompt"]})
                    await selected.request({"messages": ["next prompt"]})
                    return result

                result = asyncio.run(run(scheduler))
                self.assertEqual(result.account_id, "b")
                self.assertEqual(dict(result), response("answer"))
                self.assertEqual(first.sent[0], second.sent[0])
                self.assertEqual(len(first.sent), 1)
                self.assertEqual(scheduler.requests, 3)
                self.assertEqual(scheduler.accounts[0]["status"], "limited")
                self.assertEqual(scheduler.accounts[0]["retry_after_seconds"], 18000)

    def test_all_limited_stops_and_counts_actual_http_attempts_only(self):
        clients = [
            (
                str(index),
                FakeClient([regen.ApiRequestError(429, "QuotaExceeded", "limited")]),
            )
            for index in range(3)
        ]
        scheduler = regen.AccountPoolScheduler(clients)
        with self.assertRaisesRegex(regen.PauseRunError, "All configured"):
            asyncio.run(scheduler.request({}))
        self.assertEqual(scheduler.requests, 3)
        self.assertEqual(
            [account["requests"] for account in scheduler.accounts], [1, 1, 1]
        )

    def test_global_budget_includes_failed_attempt_before_switch(self):
        first = FakeClient([regen.ApiRequestError(429, "QuotaExceeded", "limited")])
        second = FakeClient()
        scheduler = regen.AccountPoolScheduler(
            [("a", first), ("b", second)], request_limit=1
        )
        with self.assertRaisesRegex(regen.PauseRunError, "budget"):
            asyncio.run(scheduler.request({}))
        self.assertEqual(scheduler.requests, 1)
        self.assertEqual(second.sent, [])

    def test_auth_parameter_and_permission_errors_stop_without_switching(self):
        for status in (400, 401, 403):
            first = FakeClient(
                [regen.ApiRequestError(status, "InvalidRequest", "error")]
            )
            second = FakeClient()
            scheduler = regen.AccountPoolScheduler([("a", first), ("b", second)])
            with self.assertRaises(regen.PauseRunError):
                asyncio.run(scheduler.request({}))
            self.assertEqual(second.sent, [])
            self.assertEqual(scheduler.accounts[0]["status"], "available")

    def test_filter_response_is_returned_without_switching(self):
        first = FakeClient([response("", "content_filter")])
        second = FakeClient()
        scheduler = regen.AccountPoolScheduler([("a", first), ("b", second)])
        result = asyncio.run(scheduler.request({}))
        self.assertEqual(result["choices"][0]["finish_reason"], "content_filter")
        self.assertEqual(result.account_id, "a")
        self.assertEqual(second.sent, [])

    def test_server_retry_uses_same_account_and_finite_budget(self):
        first = FakeClient(
            [regen.ApiRequestError(503, "ServerBusy", "busy", 0), response()]
        )
        second = FakeClient()
        scheduler = regen.AccountPoolScheduler([("a", first), ("b", second)], retries=1)
        self.assertEqual(asyncio.run(scheduler.request({})).account_id, "a")
        self.assertEqual(scheduler.requests, 2)
        self.assertEqual(second.sent, [])

    def test_late_limit_from_old_account_does_not_retire_new_account(self):
        class DelayedLimitClient:
            def __init__(self):
                self.count = 0

            async def post(self, _payload):
                self.count += 1
                await asyncio.sleep(0.005 if self.count == 1 else 0.025)
                raise regen.ApiRequestError(429, "QuotaExceeded", "limited")

        first, second = DelayedLimitClient(), FakeClient(delay=0.01)
        scheduler = regen.AccountPoolScheduler([("a", first), ("b", second)])

        async def run():
            return await asyncio.gather(
                scheduler.request({"id": 1}), scheduler.request({"id": 2})
            )

        results = asyncio.run(run())
        self.assertEqual([result.account_id for result in results], ["b", "b"])
        self.assertEqual(scheduler.accounts[1]["status"], "available")
        self.assertEqual(scheduler.requests, 4)

    def test_config_requires_env_references_unique_ids_and_distinct_keys(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "accounts.json"
            args = SimpleNamespace(
                accounts_file=path, api_key_env="ARK_API_KEY", export_only=False
            )
            valid = [
                {"id": "a", "api_key_env": "TEST_ACCOUNT_A"},
                {"id": "b", "api_key_env": "TEST_ACCOUNT_B"},
            ]
            with patch.dict(
                os.environ,
                {"TEST_ACCOUNT_A": "first-key", "TEST_ACCOUNT_B": "second-key"},
            ):
                path.write_text(json.dumps(valid), encoding="utf-8")
                self.assertEqual(len(regen.load_accounts(args)), 2)
                for bad in [
                    [],
                    valid + [valid[0]],
                    [{"id": "a", "api_key": "literal-secret"}],
                ]:
                    path.write_text(json.dumps(bad), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        regen.load_accounts(args)
                path.write_text(json.dumps(valid), encoding="utf-8")
                with (
                    patch.dict(os.environ, {"TEST_ACCOUNT_B": "first-key"}),
                    self.assertRaisesRegex(ValueError, "duplicate API"),
                ):
                    regen.load_accounts(args)
            args.export_only = True
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(len(regen.load_accounts(args)), 2)

    @unittest.skipUnless(importlib.util.find_spec("aiohttp"), "requires aiohttp")
    def test_real_http_failover_checkpoint_resume_and_secret_free_artifacts(self):
        requests = []
        blocked = {"key-first", "key-second"}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                key = self.headers["Authorization"].removeprefix("Bearer ")
                requests.append((key, payload))
                limited = key in blocked
                body = (
                    {"error": {"code": "QuotaExceeded", "message": f"limited: {key}"}}
                    if limited
                    else response()
                )
                self.send_response(429 if limited else 200)
                encoded = json.dumps(body).encode()
                self.send_header("Content-Length", str(len(encoded)))
                self.send_header("Content-Type", "application/json")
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
                source, output, accounts = (
                    root / "input.jsonl",
                    root / "result.jsonl",
                    root / "accounts.json",
                )
                source.write_text(
                    json.dumps({"id": "sample", "prompt": "Question"}) + "\n",
                    encoding="utf-8",
                )
                accounts.write_text(
                    json.dumps(
                        [
                            {"id": "first", "api_key_env": "TEST_ACCOUNT_A"},
                            {"id": "second", "api_key_env": "TEST_ACCOUNT_B"},
                        ]
                    ),
                    encoding="utf-8",
                )
                arguments = [
                    "--input",
                    str(source),
                    "--output",
                    str(output),
                    "--endpoint",
                    f"http://127.0.0.1:{server.server_port}/chat/completions",
                    "--model",
                    "same-model",
                    "--concurrency",
                    "2",
                    "--thinking",
                    "enabled",
                    "--accounts-file",
                    str(accounts),
                ]
                with (
                    patch.dict(
                        os.environ,
                        {"TEST_ACCOUNT_A": "key-first", "TEST_ACCOUNT_B": "key-second"},
                    ),
                    redirect_stdout(io.StringIO()),
                ):
                    self.assertEqual(regen.execute(regen.parse_args(arguments)), 2)
                    self.assertEqual(output.read_text(), "")
                    blocked.remove("key-second")
                    self.assertEqual(regen.execute(regen.parse_args(arguments)), 0)
                    self.assertEqual(regen.execute(regen.parse_args(arguments)), 0)
                self.assertEqual(
                    [key for key, _ in requests],
                    ["key-first", "key-second", "key-first", "key-second"],
                )
                self.assertEqual(requests[0][1], requests[-1][1])
                row = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(
                    row["metadata"]["generations"][0]["account_id"], "second"
                )
                self.assertNotIn(
                    "account_id", row["metadata"]["generations"][0]["response"]
                )
                for suffix in ("", ".runs.jsonl", ".stats.json"):
                    content = Path(str(output) + suffix).read_text(encoding="utf-8")
                    self.assertNotIn("key-first", content)
                    self.assertNotIn("key-second", content)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
