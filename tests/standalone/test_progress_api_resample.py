"""Live progress, graceful stop and resume without external API requests."""

# ruff: noqa: PT009, PT027 -- Runnable with stdlib unittest only.

import asyncio
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

if __package__:
    from .test_api_resample import FakeClient, regen, response
else:  # unittest discover -s tests/standalone
    from test_api_resample import FakeClient, regen, response


class ProgressTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "input.jsonl"
        self.source.write_text(
            "\n".join(
                json.dumps({"id": i, "prompt": "private input"}) for i in range(3)
            )
            + "\n",
            encoding="utf-8",
        )
        self.store = regen.Checkpoint(self.root / "state.sqlite3", {})
        self.addCleanup(self.store.db.close)
        self.store.ingest(self.source, None)
        self.progress = self.root / "progress.json"
        self.stop = self.root / "stop"

    def run_pool(self, client, *, seconds=5):
        scheduler = regen.Scheduler(client)
        with redirect_stdout(io.StringIO()):
            asyncio.run(
                regen.run_workers(
                    self.store,
                    scheduler,
                    {},
                    1,
                    seconds,
                    progress_path=self.progress,
                    stop_file=self.stop,
                )
            )
        return scheduler

    def test_stop_finishes_inflight_and_resume_skips_saved_sample(self):
        stop = self.stop

        class StopClient(FakeClient):
            async def post(self, payload):
                stop.touch()
                return await super().post(payload)

        first = StopClient(delay=0.02)
        scheduler = self.run_pool(first)
        self.assertIn("Stopped by user", scheduler.reason)
        self.assertEqual(len(first.sent), 1)
        self.assertEqual(self.store.counts(), {"complete": 1, "pending": 2})
        snapshot = json.loads(self.progress.read_text(encoding="utf-8"))
        self.assertEqual(snapshot["requests_this_run"], 1)
        self.assertEqual(snapshot["processed"], 1)
        self.assertIsNone(snapshot["eta_seconds"])
        self.stop.unlink()
        resumed = FakeClient()
        self.run_pool(resumed)
        self.assertEqual(len(resumed.sent), 2)
        self.assertEqual(self.store.counts(), {"complete": 3})

    def test_stop_after_progress_write_fails_prevents_next_admission(self):
        stop = self.stop
        replace = Path.replace

        class StopClient(FakeClient):
            async def post(self, payload):
                await asyncio.sleep(0.02)
                stop.touch()
                return await super().post(payload)

        def intermittent_replace(path, target):
            if json.loads(path.read_text(encoding="utf-8"))["state"] == "running":
                raise PermissionError("snapshot is open in another process")
            return replace(path, target)

        client = StopClient()
        with patch.object(Path, "replace", intermittent_replace):
            scheduler = self.run_pool(client)
        self.assertEqual(scheduler.requests, 1)
        self.assertIn("Stopped by user", scheduler.reason)
        self.assertEqual(self.store.counts(), {"complete": 1, "pending": 2})

    def test_existing_stop_file_prevents_all_requests(self):
        self.stop.touch()
        client = FakeClient()
        self.run_pool(client)
        self.assertEqual(client.sent, [])
        self.assertEqual(self.store.counts(), {"pending": 3})

    def test_final_progress_retries_a_busy_destination(self):
        replace = Path.replace
        attempts = []

        def busy_once(path, target):
            if json.loads(path.read_text(encoding="utf-8"))["state"] == "exporting":
                attempts.append(target)
                if len(attempts) == 1:
                    raise PermissionError("snapshot is open in another process")
            return replace(path, target)

        with patch.object(Path, "replace", busy_once):
            self.run_pool(FakeClient())
        self.assertEqual(attempts, [self.progress, self.progress])
        self.assertEqual(self.store.counts(), {"complete": 3})
        snapshot = json.loads(self.progress.read_text(encoding="utf-8"))
        self.assertEqual(snapshot["state"], "exporting")

    def test_snapshot_is_available_during_request_without_prompt_or_response(self):
        snapshots = []
        progress = self.progress

        class ObservingClient(FakeClient):
            async def post(self, payload):
                await asyncio.sleep(0.02)
                snapshots.append(json.loads(progress.read_text(encoding="utf-8")))
                return response("private answer", reasoning="private reasoning")

        self.run_pool(ObservingClient())
        self.assertEqual(snapshots[0]["state"], "running")
        self.assertEqual(snapshots[0]["counts"]["pending"], 3)
        self.assertNotIn("private", json.dumps(snapshots))

    def test_timeout_preserves_pending_and_records_reason(self):
        self.run_pool(FakeClient(delay=10), seconds=0.02)
        snapshot = json.loads(self.progress.read_text(encoding="utf-8"))
        self.assertEqual(snapshot["counts"], {"pending": 3})
        self.assertIn("runtime limit", snapshot["stop_reason"])

    def test_export_only_and_invalid_input_have_distinct_final_states(self):
        for invalid in (False, True):
            with self.subTest(invalid=invalid):
                output = self.root / f"result-{invalid}.jsonl"
                if invalid:
                    self.source.write_text("not json\n", encoding="utf-8")
                args = regen.parse_args(
                    [
                        "--input",
                        str(self.source),
                        "--output",
                        str(output),
                        "--endpoint",
                        "https://example.test/chat/completions",
                        "--model",
                        "local-test",
                        "--concurrency",
                        "1",
                        "--thinking",
                        "enabled",
                        "--export-only",
                    ]
                )
                with redirect_stdout(io.StringIO()):
                    if invalid:
                        with self.assertRaises(ValueError):
                            regen.execute(args)
                    else:
                        self.assertEqual(regen.execute(args), 0)
                snapshot = json.loads(
                    Path(str(output) + ".progress.json").read_text(encoding="utf-8")
                )
                self.assertEqual(snapshot["state"], "error" if invalid else "validated")


if __name__ == "__main__":
    unittest.main()
