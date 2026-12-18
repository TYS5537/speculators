#!/usr/bin/env python3
"""Resumable text or agentic regeneration through a remote Chat Completions API.

Only aiohttp is required; no model, tokenizer, GPU or speculators install is needed.
SQLite commits each returned generation before another turn is requested.
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import sys
import time
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http import HTTPStatus
from pathlib import Path
from urllib.parse import urlsplit

TERMINAL = {"complete", "length", "filtered"}
RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504}
MAX_TEMPERATURE = 2.0


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def write_progress(path, **state):
    """Publish an advisory snapshot, allowing Windows readers time to close it."""
    if path is None:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = (
        json.dumps(
            {**state, "updated_at": datetime.now(timezone.utc).isoformat()},
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    try:
        temporary.write_text(payload, encoding="utf-8")
        for delay in (0.05, 0.1, 0):
            try:
                temporary.replace(path)
                return
            except PermissionError:
                if not delay:
                    raise
                time.sleep(delay)
    except OSError as exc:
        print(f"Could not update progress: {exc}", file=sys.stderr)


def read_progress(path):
    try:
        snapshot = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return snapshot if isinstance(snapshot, dict) else {}


def final_progress_state(export_only, pending, reason):
    if export_only:
        return "validated"
    if reason == "error; see stderr":
        return "error"
    return "paused" if pending else "completed"


def validate_output_paths(source, output_paths, accounts_file):
    if source in output_paths:
        raise ValueError("Input and output/artifact paths must differ")
    if accounts_file and accounts_file.resolve() in output_paths:
        raise ValueError("Account configuration and output/artifact paths must differ")


def validate_existing_output(output, state_path, mode):
    """Check before checkpoint initialization can create missing tables."""
    if not output.exists():
        return
    error = "Existing output has no usable checkpoint; choose a new output path"
    if not state_path.is_file():
        raise ValueError(error)
    try:
        with closing(sqlite3.connect(state_path)) as db:
            if not db.execute("SELECT value FROM config").fetchone():
                raise ValueError(error)
            query = (
                "SELECT 1 FROM prefix_samples WHERE status='complete' LIMIT 1"
                if mode == "assistant-prefix"
                else "SELECT 1 FROM conversations "
                "WHERE status IN ('complete','length') LIMIT 1"
            )
            if output.stat().st_size and not db.execute(query).fetchone():
                raise ValueError(error)
    except sqlite3.Error as exc:
        raise ValueError(error) from exc


def add_token_counts(summary, response):
    """Optional usage metadata must never prevent export of saved responses."""
    usage = response.get("usage")
    if isinstance(usage, dict):
        for field in ("prompt_tokens", "completion_tokens"):
            value = usage.get(field)
            if type(value) is int and value >= 0:
                summary[field] += value


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_message(message):
    if not isinstance(message, dict) or message.get("tool_calls"):
        raise ValueError("Tool calls and non-object messages are unsupported")
    role = message.get("role") or message.get("from")
    role = {"human": "user", "gpt": "assistant"}.get(role, role)
    if role not in {"system", "user", "assistant"}:
        raise ValueError(f"Unsupported role: {role!r}")
    if role == "assistant":
        return None
    content = message.get("content", message.get("value"))
    if not isinstance(content, str) or not content.strip():
        raise ValueError("System/user content must be non-empty plain text")
    return {"role": role, "content": content}


def source_turns(row):
    """Keep prompts, replacing every original assistant turn during generation."""
    if not isinstance(row, dict) or row.get("tools"):
        raise ValueError("Each input row must be a text conversation without tools")
    messages = row.get("messages") or row.get("conversations") or row.get("prompt")
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected prompt, messages or conversations")
    turns = []
    for message in messages:
        turn = source_message(message)
        if turn is None:
            continue
        if turn["role"] == "system" and turns:
            raise ValueError("A system message is only supported at the beginning")
        turns.append(turn)
    if not any(turn["role"] == "user" for turn in turns):
        raise ValueError("Conversation has no user prompt")
    return turns


@contextmanager
def output_lock(path):
    """OS lock released on process exit, including a crash; file may remain."""
    with path.open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt  # noqa: PLC0415 -- Platform-specific locking.

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl  # noqa: PLC0415 -- Platform-specific locking.

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@contextmanager
def initialize_checkpoint(path, identity):
    """Check run identity and commit the schema before returning an open DB."""
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("CREATE TABLE IF NOT EXISTS config (value TEXT NOT NULL)")
            existing = db.execute("SELECT value FROM config").fetchone()
            if existing and json.loads(existing[0]) != identity:
                raise ValueError(
                    "Checkpoint input/model/parameters differ; use a new output"
                )
            if not existing:
                db.execute("INSERT INTO config VALUES (?)", (json_text(identity),))
            yield db
    except BaseException:
        db.close()
        raise


@contextmanager
def jsonl_writer(output, encode=json_text):
    """Publish a complete export only after the temporary file has been synced."""
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as destination:

        def write(row):
            destination.write(encode(row) + "\n")

        yield write
        destination.flush()
        os.fsync(destination.fileno())
    temporary.replace(output)


class Checkpoint:
    """One transactional record per source conversation, including partial history."""

    def __init__(self, path, identity):
        with initialize_checkpoint(path, identity) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS conversations ("
                "id TEXT PRIMARY KEY, ordinal INTEGER UNIQUE, turns TEXT, "
                "next_turn INTEGER, messages TEXT, generations TEXT, status TEXT)"
            )
        self.db = db

    def ingest(self, path, limit):
        """Validate the entire selected input before spending any API requests."""
        ids = set()
        with self.db, Path(path).open(encoding="utf-8-sig") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                if limit is not None and len(ids) >= limit:
                    break
                try:
                    row = json.loads(line)
                    turns = source_turns(row)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"Input line {line_number}: {exc}") from exc
                primary_id = row.get("id")
                if primary_id is None or primary_id == "":
                    primary_id = row.get("uuid")
                if primary_id is None or primary_id == "":
                    primary_id = hashlib.sha256(json_text(row).encode()).hexdigest()
                primary_id = str(primary_id)
                if primary_id in ids:
                    raise ValueError(f"Duplicate input id at line {line_number}")
                ids.add(primary_id)
                self.db.execute(
                    "INSERT OR IGNORE INTO conversations VALUES (?, ?, ?, 0, "
                    "'[]', '[]', 'pending')",
                    (primary_id, len(ids), json_text(turns)),
                )

    def pending_ids(self):
        # Only IDs are loaded into memory, never the full dataset or generations.
        return [
            row[0]
            for row in self.db.execute(
                "SELECT id FROM conversations WHERE status='pending' ORDER BY ordinal"
            )
        ]

    def counts(self):
        return dict(
            self.db.execute(
                "SELECT status, COUNT(*) FROM conversations GROUP BY status"
            )
        )

    def load(self, primary_id):
        turns, index, messages, generations = self.db.execute(
            "SELECT turns, next_turn, messages, generations "
            "FROM conversations WHERE id=?",
            (primary_id,),
        ).fetchone()
        return json.loads(turns), index, json.loads(messages), json.loads(generations)

    def save(self, primary_id, index, messages, generations, status):
        with self.db:
            self.db.execute(
                "UPDATE conversations SET next_turn=?, messages=?, generations=?, "
                "status=? WHERE id=?",
                (
                    index,
                    json_text(messages),
                    json_text(generations),
                    status,
                    primary_id,
                ),
            )

    def export(self, output, identity):
        """Rebuild JSONL from committed rows, so resume never duplicates output."""
        summary = {
            "conversations": 0,
            "pending": 0,
            "complete": 0,
            "length": 0,
            "filtered": 0,
            "generations": 0,
            "length_generations": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
        with jsonl_writer(output) as write:
            for primary_id, messages, encoded_generations, status in self.db.execute(
                "SELECT id, messages, generations, status "
                "FROM conversations ORDER BY ordinal"
            ):
                generations = json.loads(encoded_generations)
                summary["conversations"] += 1
                summary[status] += 1
                for generation in generations:
                    response = generation["response"]
                    summary["generations"] += 1
                    reason = response["choices"][0].get("finish_reason")
                    summary["length_generations"] += reason == "length"
                    add_token_counts(summary, response)
                if status not in {"complete", "length"}:
                    continue
                write(
                    {
                        "id": primary_id,
                        "messages": json.loads(messages),
                        "metadata": {
                            "status": status,
                            "endpoint": identity["endpoint"],
                            "request_parameters": identity["request_parameters"],
                            "generations": generations,
                            "token_ids_verified": False,
                        },
                    }
                )
        count = summary["generations"]
        summary["length_generation_rate"] = (
            summary["length_generations"] / count if count else None
        )
        return summary


class PauseRunError(Exception):
    """Leave pending work resumable rather than treating quota failures as data."""


class ApiRequestError(Exception):
    def __init__(self, status, code, message, retry_after=None):
        super().__init__(f"HTTP {status} {code}: {message}")
        self.status = status
        self.code = str(code)
        self.retry_after = retry_after


class AccountResponse(dict):
    """Attach local routing metadata without modifying the provider response JSON."""

    def __init__(self, data, account_id):
        super().__init__(data)
        self.account_id = account_id


def load_accounts(args):  # noqa: C901 -- Validate the credential pool before networking.
    """Read aliases and environment variable references, never literal API keys."""
    if args.accounts_file:
        accounts = json.loads(args.accounts_file.read_text(encoding="utf-8-sig"))
        if not isinstance(accounts, list) or not accounts:
            raise ValueError("--accounts-file must contain a non-empty JSON array")
    else:
        accounts = [{"id": "default", "api_key_env": args.api_key_env}]
    result, ids, envs, keys = [], set(), set(), set()
    for account in accounts:
        if not isinstance(account, dict) or set(account) != {"id", "api_key_env"}:
            raise ValueError("Each account must contain only id and api_key_env")
        alias, env = account["id"], account["api_key_env"]
        if not isinstance(alias, str) or not re.fullmatch(r"[\w.-]{1,64}", alias):
            raise ValueError(
                "Account id must be a short alias using letters/digits/_.-"
            )
        if not isinstance(env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env):
            raise ValueError("api_key_env must name an environment variable")
        if alias in ids or env in envs:
            raise ValueError(
                "Account aliases and environment variable names must be unique"
            )
        key = os.environ.get(env, "")
        if not args.export_only:
            if not key:
                raise ValueError(f"Set the {env} environment variable")
            if key != key.strip() or any(char.isspace() for char in key):
                raise ValueError(f"Remove whitespace from the {env} credential")
            if key in keys:
                raise ValueError("Account pool contains duplicate API credentials")
        ids.add(alias)
        envs.add(env)
        keys.add(key)
        result.append({**account, "api_key": key})
    return result


def retry_after_seconds(value):
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = parsedate_to_datetime(value).timestamp() - time.time()
        except (ValueError, TypeError, OverflowError):
            return None
    return max(0.0, seconds) if math.isfinite(seconds) else None


class HttpClient:
    def __init__(self, session, endpoint, timeout, api_key):
        self.session = session
        self.endpoint = endpoint
        self.timeout = timeout
        self.api_key = api_key

    async def post(self, payload):
        import aiohttp  # noqa: PLC0415 -- Optional for offline export and unit tests.

        try:
            async with self.session.post(
                self.endpoint,
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
                allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=self.timeout),
            ) as response:
                text = await response.text()
                try:
                    data = json.loads(text)
                except ValueError:
                    data = {}
                if response.status != HTTPStatus.OK:
                    error = (data.get("error") or {}) if isinstance(data, dict) else {}
                    if not isinstance(error, dict):
                        error = {}
                    message = str(error.get("message") or text)
                    message = message.replace(self.api_key, "<redacted>")[:2000]
                    raise ApiRequestError(
                        response.status,
                        error.get("code", ""),
                        message,
                        retry_after_seconds(response.headers.get("Retry-After")),
                    )
                if not isinstance(data, dict) or not data.get("choices"):
                    raise PauseRunError("API returned no Chat Completions choices")
                return data
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            # A lost response might still be billed server-side. The retry budget
            # is finite; remote exactly-once execution is not guaranteed.
            raise ApiRequestError(0, "TransportError", type(exc).__name__) from exc


class Scheduler:
    """Shared request admission/cooldown; workers never exceed concurrency."""

    def __init__(self, client, *, retries=3, rpm=None, request_limit=None):
        self.client = client
        self.retries = retries
        self.interval = 60.0 / rpm if rpm else 0.0
        self.request_limit = request_limit
        self.requests = 0
        self.cooldown_until = 0.0
        self.next_request = 0.0
        self.reason = None
        self.stop_file = None
        self.lock = asyncio.Lock()

    def choose_client(self):
        """Called under the admission lock immediately before counting an attempt."""
        return self.client

    def availability_wait(self):
        return 0.0

    def quota_wait_status(self):
        return {}

    def check_stop_file(self):
        if not self.reason and self.stop_file and self.stop_file.exists():
            self.reason = "Stopped by user; finishing in-flight requests"
            return True
        return False

    async def admit(self):
        while True:
            async with self.lock:
                self.check_stop_file()
                if self.reason:
                    raise PauseRunError(self.reason)
                if (
                    self.request_limit is not None
                    and self.requests >= self.request_limit
                ):
                    raise PauseRunError(
                        "Local request budget reached (includes retries)"
                    )
                now = time.monotonic()
                wait = max(
                    self.cooldown_until - now,
                    self.next_request - now,
                    self.availability_wait(),
                )
                if wait <= 0:
                    selected = self.choose_client()
                    self.next_request = now + self.interval
                    self.requests += 1
                    return selected
            await asyncio.sleep(min(wait, 1.0))

    async def request(self, payload):
        for attempt in range(self.retries + 1):
            await self.admit()
            try:
                return await self.client.post(payload)
            except ApiRequestError as exc:
                quota = "QuotaExceeded" in exc.code or "SetLimitExceeded" in exc.code
                if (
                    quota
                    or exc.status not in RETRYABLE | {0}
                    or attempt == self.retries
                ):
                    self.reason = str(exc)
                    raise PauseRunError(self.reason) from exc
                delay = exc.retry_after
                if delay is None:
                    delay = min(60, 2 ** (attempt + 1)) + random.random()
                # One shared cooldown prevents each worker from independently
                # hammering a limit after another worker has already seen 429.
                self.cooldown_until = max(
                    self.cooldown_until,
                    time.monotonic() + delay,
                )
                print(f"Retrying after {delay:.1f}s: {exc}", file=sys.stderr)
        raise AssertionError("unreachable")


class AccountPoolScheduler(Scheduler):
    """Fail over on limits; optionally retry exhausted accounts after a cooldown."""

    def __init__(self, clients, *, quota_retry_seconds=None, **kwargs):
        if not clients:
            raise ValueError("Account pool must not be empty")
        super().__init__(clients[0][1], **kwargs)
        self.clients = clients
        self.current = 0
        self.quota_retry_seconds = quota_retry_seconds
        self.retry_deadlines = [0.0] * len(clients)
        self.epochs = [0] * len(clients)
        self.accounts = [
            {"id": alias, "status": "available", "requests": 0, "responses": 0}
            for alias, _ in clients
        ]

    def quota_wait_status(self):
        if self.quota_retry_seconds is None or any(
            account["status"] == "available" for account in self.accounts
        ):
            return {}
        index = min(range(len(self.accounts)), key=self.retry_deadlines.__getitem__)
        return {
            "quota_retry_at": self.accounts[index]["retry_at"],
            "quota_retry_seconds_remaining": max(
                0, math.ceil(self.retry_deadlines[index] - time.monotonic())
            ),
        }

    def availability_wait(self):
        if not self.quota_wait_status():
            return 0.0
        index = min(range(len(self.accounts)), key=self.retry_deadlines.__getitem__)
        remaining = self.retry_deadlines[index] - time.monotonic()
        if remaining > 0:
            return remaining
        self.accounts[index]["status"] = "available"
        self.accounts[index].pop("retry_at", None)
        self.epochs[index] += 1
        self.current = index
        print(
            f"Quota wait finished; retrying account {self.accounts[index]['id']}",
            file=sys.stderr,
        )
        return 0.0

    def choose_client(self):
        while self.current < len(self.accounts):
            if self.accounts[self.current]["status"] == "available":
                self.accounts[self.current]["requests"] += 1
                return (
                    self.current,
                    self.clients[self.current][1],
                    self.epochs[self.current],
                )
            self.current += 1
        self.reason = "All configured API accounts are limited; resume after recovery"
        raise PauseRunError(self.reason)

    def retire_account(self, index, exc, epoch=None):
        # Use the account that sent this request, not the currently selected one:
        # another worker may already have switched while this response was in flight.
        account = self.accounts[index]
        if account["status"] == "limited" or (
            epoch is not None and epoch != self.epochs[index]
        ):
            return
        account.update(
            status="limited",
            limited_at=datetime.now(timezone.utc).isoformat(),
            error_status=exc.status,
            error_code=exc.code,
            retry_after_seconds=exc.retry_after,
        )
        if self.quota_retry_seconds is not None:
            self.retry_deadlines[index] = time.monotonic() + self.quota_retry_seconds
            account["retry_at"] = datetime.fromtimestamp(
                time.time() + self.quota_retry_seconds, timezone.utc
            ).isoformat()
        print(
            f"Account {account['id']} limited (HTTP {exc.status} {exc.code}); "
            + (
                f"retry eligible at {account['retry_at']} "
                "if no other account is available"
                if self.quota_retry_seconds is not None
                else "switching to the next available account"
            ),
            file=sys.stderr,
        )

    async def request(self, payload):
        attempt = 0
        while True:
            index, client, epoch = await self.admit()
            try:
                data = await client.post(payload)
            except ApiRequestError as exc:
                quota = any(
                    code in exc.code.lower()
                    for code in ("quotaexceeded", "setlimitexceeded")
                )
                if exc.status == HTTPStatus.TOO_MANY_REQUESTS or quota:
                    self.retire_account(index, exc, epoch)
                    continue
                if exc.status not in RETRYABLE | {0} or attempt >= self.retries:
                    self.reason = str(exc)
                    raise PauseRunError(self.reason) from exc
                delay = exc.retry_after
                if delay is None:
                    delay = min(60, 2 ** (attempt + 1)) + random.random()
                attempt += 1
                self.cooldown_until = max(self.cooldown_until, time.monotonic() + delay)
                print(f"Retrying after {delay:.1f}s: {exc}", file=sys.stderr)
            else:
                self.accounts[index]["responses"] += 1
                return AccountResponse(data, self.accounts[index]["id"])


def assistant_response(data):
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("choices"), list)
        or len(data["choices"]) != 1
        or not isinstance(data["choices"][0], dict)
    ):
        raise PauseRunError("Expected exactly one Chat Completions choice")
    choice = data["choices"][0]
    message = choice.get("message") or {}
    if not isinstance(message, dict):
        raise PauseRunError("Expected an assistant message object")
    reason = choice.get("finish_reason")
    if message.get("tool_calls") or reason == "tool_calls":
        raise PauseRunError("Unexpected tool call; this script supports text-only data")
    if reason not in {"stop", "length", "content_filter"}:
        raise PauseRunError(f"Unsupported finish_reason: {reason!r}")
    content = message.get("content")
    if content is None:
        content = ""
    reasoning = message.get("reasoning_content")
    if not isinstance(content, str) or (
        reasoning is not None and not isinstance(reasoning, str)
    ):
        raise PauseRunError("Expected text content/reasoning_content")
    if reason == "stop" and not content.strip():
        raise PauseRunError("Empty final answer; pending conversation retained")
    assistant = {"role": "assistant", "content": content}
    if reasoning is not None:
        assistant["reasoning_content"] = reasoning
    return assistant, reason


async def regenerate(primary_id, checkpoint, scheduler, parameters):
    turns, index, messages, generations = checkpoint.load(primary_id)
    while index < len(turns):
        prompt = [*messages, turns[index]]
        if turns[index]["role"] == "system":
            messages = prompt
            index += 1
            continue
        # Prior-turn reasoning is saved for training/review but not sent as
        # ordinary multi-turn chat context (there are no tool continuations).
        request_messages = [
            {key: value for key, value in message.items() if key != "reasoning_content"}
            for message in prompt
        ]
        data = await scheduler.request({**parameters, "messages": request_messages})
        assistant, reason = assistant_response(data)
        messages = [*prompt, assistant]
        generations.append(
            {
                "source_turn": index,
                "received_at": datetime.now(timezone.utc).isoformat(),
                "account_id": getattr(data, "account_id", None),
                "response": data,
            }
        )
        index += 1
        status = {"length": "length", "content_filter": "filtered"}.get(reason)
        status = status or ("complete" if index == len(turns) else "pending")
        checkpoint.save(primary_id, index, messages, generations, status)
        if status in TERMINAL:
            return


async def run_workers(  # noqa: C901
    checkpoint,
    scheduler,
    parameters,
    concurrency,
    max_seconds,
    *,
    progress_path=None,
    stop_file=None,
):
    pending = iter(checkpoint.pending_ids())
    started = time.monotonic()
    initial = checkpoint.counts()
    initial_finished = sum(initial.values()) - initial.get("pending", 0)

    def publish(state=None):
        counts = checkpoint.counts()
        elapsed = time.monotonic() - started
        total = sum(counts.values())
        finished = total - counts.get("pending", 0)
        rate = (finished - initial_finished) / elapsed if elapsed > 0 else 0
        retrying = scheduler.cooldown_until > time.monotonic()
        quota_wait = scheduler.quota_wait_status()
        state = state or (
            "stopping"
            if scheduler.reason
            else "waiting_quota"
            if quota_wait
            else "retrying"
            if retrying
            else "running"
        )
        accounts = getattr(scheduler, "accounts", [])
        current = getattr(scheduler, "current", len(accounts))
        write_progress(
            progress_path,
            state=state,
            pid=os.getpid(),
            elapsed_seconds=round(elapsed, 1),
            requests_this_run=scheduler.requests,
            counts=counts,
            total=total,
            processed=finished,
            processed_per_minute=round(rate * 60, 2),
            eta_seconds=round(counts.get("pending", 0) / rate)
            if rate > 0 and state == "running"
            else None,
            current_account=accounts[current]["id"]
            if current < len(accounts)
            else None,
            accounts=accounts,
            stop_reason=scheduler.reason,
            **quota_wait,
        )

    async def report_progress():
        next_log = 0.0
        next_snapshot = 0.0
        while True:
            now = time.monotonic()
            if scheduler.check_stop_file():
                next_snapshot = 0.0
            if now >= next_snapshot:
                publish()
                next_snapshot = now + 5
            if now >= next_log:
                print(
                    f"Elapsed {now - started:.0f}s | "
                    f"requests={scheduler.requests} | {checkpoint.counts()}",
                    flush=True,
                )
                next_log = now + 30
            await asyncio.sleep(1)

    async def worker():
        while not scheduler.reason:
            primary_id = next(pending, None)
            if primary_id is None:
                return
            try:
                if getattr(checkpoint, "mode", None) == "assistant-prefix":
                    data = await scheduler.request(
                        checkpoint.payload(primary_id, parameters)
                    )
                    checkpoint.save_response(primary_id, data)
                else:
                    await regenerate(primary_id, checkpoint, scheduler, parameters)
            except PauseRunError as exc:
                scheduler.reason = str(exc)
                return

    scheduler.stop_file = stop_file
    if stop_file and stop_file.exists():
        scheduler.reason = "Stop file exists; remove it before resuming"
    tasks = [asyncio.create_task(worker()) for _ in range(concurrency)]
    reporter = asyncio.create_task(report_progress())
    try:
        gather = asyncio.gather(*tasks)
        if max_seconds is None:
            await gather
        else:
            await asyncio.wait_for(gather, timeout=max_seconds)
    except asyncio.TimeoutError:
        scheduler.reason = "Local runtime limit reached; resume pending conversations"
    finally:
        reporter.cancel()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, reporter, return_exceptions=True)
        publish("exporting")
    return scheduler.reason


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than zero")
    return number


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Local UTF-8 JSONL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", required=True, help="Full /chat/completions URL")
    parser.add_argument("--model", required=True, help="Exact model or endpoint ID")
    parser.add_argument(
        "--mode",
        choices=["text", "assistant-prefix"],
        default="text",
        help="Use assistant-prefix for Nemotron Agentic v1/v2",
    )
    parser.add_argument("--dataset-id", help="Source dataset name for provenance")
    parser.add_argument("--dataset-subset", help="Source subset, e.g. tool_calling")
    parser.add_argument("--dataset-revision", help="Source dataset commit/revision")
    parser.add_argument(
        "--invalid-source",
        choices=["error", "skip"],
        default="error",
        help="Assistant-prefix: stop at invalid sources or record and skip them",
    )
    parser.add_argument(
        "--parallel-tool-calls",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override source parallel_tool_calls; otherwise preserve it if present",
    )
    parser.add_argument("--concurrency", type=positive_int, required=True)
    parser.add_argument("--api-key-env", default="ARK_API_KEY")
    parser.add_argument(
        "--accounts-file",
        type=Path,
        help="JSON list of account id/api_key_env pairs; switch on quota/429 limits",
    )
    parser.add_argument("--max-completion-tokens", type=positive_int, default=16384)
    parser.add_argument("--thinking", choices=["enabled", "disabled"], required=True)
    parser.add_argument("--temperature", type=float)
    parser.add_argument(
        "--top-p", type=float, help="Nucleus sampling threshold in [0, 1]"
    )
    parser.add_argument("--rpm", type=positive, help="Optional local request pacing")
    parser.add_argument("--request-timeout", type=positive, default=600)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--max-requests", type=positive_int, help="Per-run request budget"
    )
    parser.add_argument(
        "--max-runtime-hours", type=positive, help="Optional local timer"
    )
    parser.add_argument(
        "--quota-retry-hours",
        type=positive,
        help="When all accounts are limited, retry after this cooldown; unset stops",
    )
    parser.add_argument(
        "--limit", type=positive_int, help="First N source conversations"
    )
    parser.add_argument("--export-only", action="store_true", help="No API calls")
    args = parser.parse_args(argv)
    parts = urlsplit(args.endpoint)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
        or not parts.path.endswith("/chat/completions")
    ):
        parser.error(
            "--endpoint must be an HTTP(S) /chat/completions URL without credentials"
        )
    if parts.scheme == "http" and parts.hostname not in {
        "localhost",
        "127.0.0.1",
        "::1",
    }:
        parser.error("Use HTTPS for remote API credentials")
    if args.max_retries < 0:
        parser.error("--max-retries must be >= 0")
    if args.temperature is not None and not (0 <= args.temperature <= MAX_TEMPERATURE):
        parser.error("--temperature must be between 0 and 2")
    if args.top_p is not None and not (0 <= args.top_p <= 1):
        parser.error("--top-p must be between 0 and 1")
    if args.parallel_tool_calls is not None and args.mode != "assistant-prefix":
        parser.error("--parallel-tool-calls requires --mode assistant-prefix")
    return args


async def call_api(args, checkpoint, parameters, accounts):
    import aiohttp  # noqa: PLC0415 -- Export-only mode needs no HTTP dependency.

    async with aiohttp.ClientSession(
        headers={"Content-Type": "application/json"},
        connector=aiohttp.TCPConnector(limit=args.concurrency),
    ) as session:
        clients = [
            (
                account["id"],
                HttpClient(
                    session, args.endpoint, args.request_timeout, account["api_key"]
                ),
            )
            for account in accounts
        ]
        options = {
            "retries": args.max_retries,
            "rpm": args.rpm,
            "request_limit": args.max_requests,
        }
        use_pool = bool(args.accounts_file or args.quota_retry_hours)
        scheduler = (
            AccountPoolScheduler(
                clients,
                quota_retry_seconds=args.quota_retry_hours * 3600
                if args.quota_retry_hours
                else None,
                **options,
            )
            if use_pool
            else Scheduler(clients[0][1], **options)
        )
        reason = await run_workers(
            checkpoint,
            scheduler,
            parameters,
            args.concurrency,
            args.max_runtime_hours * 3600 if args.max_runtime_hours else None,
            progress_path=Path(str(args.output.resolve()) + ".progress.json"),
            stop_file=Path(str(args.output.resolve()) + ".stop"),
        )
        return {
            "stop_reason": reason,
            "requests_this_run": scheduler.requests,
            **({"accounts": scheduler.accounts} if use_pool else {}),
        }


def execute(args):
    output = args.output.resolve()
    source = args.input.resolve(strict=True)
    state_path = Path(str(output) + ".sqlite3")
    output_paths = [output, state_path] + [
        Path(str(output) + suffix)
        for suffix in (
            ".lock",
            ".runs.jsonl",
            ".stats.json",
            ".tmp",
            ".rejected.jsonl",
            ".rejected.jsonl.tmp",
            ".sqlite3-journal",
            ".progress.json",
            ".progress.json.tmp",
            ".stop",
        )
    ]
    validate_output_paths(source, output_paths, args.accounts_file)
    accounts = load_accounts(args)
    parameters = {
        "model": args.model,
        "stream": False,
        "max_completion_tokens": args.max_completion_tokens,
        "thinking": {"type": args.thinking},
    }
    if args.temperature is not None:
        parameters["temperature"] = args.temperature
    if args.top_p is not None:
        parameters["top_p"] = args.top_p
    if args.parallel_tool_calls is not None:
        parameters["parallel_tool_calls"] = args.parallel_tool_calls
    identity = {
        "schema_version": 1,
        "input_sha256": sha256_file(source),
        "limit": args.limit,
        "endpoint": args.endpoint,
        "request_parameters": parameters,
    }
    checkpoint_type = Checkpoint
    helper_path = None
    if args.mode == "assistant-prefix":
        from agentic_prefix import PrefixCheckpoint  # noqa: PLC0415

        checkpoint_type = PrefixCheckpoint
        helper_path = Path(__file__).with_name("agentic_prefix.py")
        identity.update(
            schema_version=2,
            mode=args.mode,
            invalid_source=args.invalid_source,
            reasoning_policy="v4-preserve-all-with-tools",
            source={
                "dataset": args.dataset_id or source.name,
                "subset": args.dataset_subset,
                "revision": args.dataset_revision,
            },
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output_lock(Path(str(output) + ".lock")):
        validate_existing_output(output, state_path, args.mode)
        checkpoint = checkpoint_type(state_path, identity)
        progress_path = Path(str(output) + ".progress.json")
        write_progress(progress_path, state="preparing", pid=os.getpid(), counts={})
        run_result = {
            "stop_reason": "export_only" if args.export_only else "not_started"
        }
        try:
            checkpoint.ingest(source, args.limit)
            record = {
                "started_at": datetime.now(timezone.utc).isoformat(),
                "identity": identity,
                "script_sha256": sha256_file(__file__),
                "agentic_helper_sha256": sha256_file(helper_path)
                if helper_path
                else None,
                "python": sys.version,
                "accounts": [
                    {"id": account["id"], "api_key_env": account["api_key_env"]}
                    for account in accounts
                ],
                "options": {
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()
                },
            }
            with Path(str(output) + ".runs.jsonl").open(
                "a", encoding="utf-8"
            ) as history:
                history.write(json_text(record) + "\n")
            try:
                if not args.export_only:
                    run_result = asyncio.run(
                        call_api(args, checkpoint, parameters, accounts)
                    )
            except KeyboardInterrupt:
                run_result = {"stop_reason": "interrupted"}
            except Exception:
                run_result = {"stop_reason": "error; see stderr"}
                raise
            finally:
                summary = {**checkpoint.export(output, identity), **run_result}
                Path(str(output) + ".stats.json").write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                progress = read_progress(progress_path)
                state = final_progress_state(
                    args.export_only, summary["pending"], run_result.get("stop_reason")
                )
                write_progress(
                    progress_path,
                    **{
                        **progress,
                        "state": state,
                        "counts": checkpoint.counts(),
                        "eta_seconds": None,
                        "stop_reason": run_result.get("stop_reason"),
                    },
                )
                print(json.dumps(summary, ensure_ascii=False, indent=2))
        except Exception:
            write_progress(
                progress_path,
                state="error",
                pid=os.getpid(),
                counts=checkpoint.counts(),
                stop_reason="Input or execution error; see stderr log",
            )
            raise
        finally:
            checkpoint.db.close()
    return 2 if summary["pending"] and not args.export_only else 0


def main():
    args = parse_args()
    try:
        return execute(args)
    except (ValueError, OSError, sqlite3.Error, ImportError) as exc:
        message = str(exc)
        key = os.environ.get(args.api_key_env)
        if key:
            message = message.replace(key, "<redacted>")
        print(f"Error: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
