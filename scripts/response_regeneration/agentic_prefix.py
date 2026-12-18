"""Nemotron v1/v2 normalization and independent assistant-prefix checkpoints.

No tool is executed. Original tool results only accompany original tool calls.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from api_resample import add_token_counts, initialize_checkpoint, jsonl_writer


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def decoded(value):
    return json.loads(value) if isinstance(value, str) else value


def normalize_tools(value):
    tools = decoded(value) if value else []
    if not isinstance(tools, list):
        raise ValueError("tools must be a list or JSON-encoded list")
    result, names = [], {}
    for raw_tool in tools:
        tool = decoded(raw_tool)
        if not isinstance(tool, dict) or tool.get("type", "function") != "function":
            raise ValueError("Only function tool schemas are supported")
        function = decoded(tool.get("function"))
        if not isinstance(function, dict):
            raise ValueError("Missing tool function schema")
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("Tool names must be non-empty")
        parameters = decoded(function.get("parameters", {}))
        if not isinstance(parameters, dict):
            raise ValueError(f"Tool {name}: parameters must be a JSON schema object")
        normalized = {
            "type": "function",
            "function": {**function, "parameters": parameters},
        }
        if name in names:
            if normalized != names[name]:
                raise ValueError(f"Conflicting duplicate tool schema: {name}")
            continue
        result.append(normalized)
        names[name] = normalized
    return result


def normalize_calls(value, tools, *, source_index=None):
    calls = decoded(value)
    if not isinstance(calls, list) or not calls:
        raise ValueError("tool_calls must be a non-empty array")
    names = {tool["function"]["name"] for tool in tools}
    result, ids = [], set()
    for index, raw_call in enumerate(calls):
        call = decoded(raw_call)
        if not isinstance(call, dict) or call.get("type", "function") != "function":
            raise ValueError("Only function calls are supported")
        function = decoded(call.get("function"))
        if not isinstance(function, dict) or function.get("name") not in names:
            raise ValueError("Called function is absent from tools")
        arguments = decoded(function.get("arguments"))
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must decode to a JSON object")
        # Reject NaN/Infinity even if accepted by Python's JSON decoder.
        encoded = dumps(arguments)
        call_id = call.get("id")
        if not call_id and source_index is not None:
            call_id = f"source_{source_index}_{index}"
        if not isinstance(call_id, str) or not call_id or call_id in ids:
            raise ValueError("Tool call IDs must be non-empty and unique")
        ids.add(call_id)
        result.append(
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": function["name"],
                    "arguments": function["arguments"]
                    if isinstance(function["arguments"], str)
                    else encoded,
                },
            }
        )
    return result


def normalize_message(raw, tools, index):  # noqa: C901 -- Explicit wire schema checks.
    raw = decoded(raw)
    if not isinstance(raw, dict):
        raise ValueError("Expected a message object or JSON-encoded object")
    role = raw.get("role")
    if role not in {"system", "user", "assistant", "tool"}:
        raise ValueError(f"Unsupported message role: {role!r}")
    if raw.get("function_call"):
        raise ValueError("Legacy function_call must be converted to tool_calls")
    content = raw.get("content")
    if content is None and role == "assistant":
        content = ""
    if role == "tool" and not isinstance(content, str):
        content = dumps(content)
    if not isinstance(content, str):
        raise ValueError("Only text messages and JSON tool results are supported")
    message = {"role": role, "content": content}
    if role == "assistant":
        if raw.get("tool_calls"):
            message["tool_calls"] = normalize_calls(
                raw["tool_calls"], tools, source_index=index
            )
        reasoning = [
            raw[key]
            for key in ("reasoning_content", "reasoning")
            if raw.get(key) is not None
        ]
        if any(not isinstance(value, str) for value in reasoning):
            raise ValueError("Assistant reasoning must be text")
        if len(set(reasoning)) > 1:
            raise ValueError("Conflicting reasoning fields")
        if reasoning:
            message["reasoning_content"] = reasoning[0]
    elif raw.get("tool_calls"):
        raise ValueError("Only assistant messages can call tools")
    if role == "tool":
        for key in ("name", "tool_call_id"):
            if raw.get(key) is not None:
                message[key] = raw[key]
    return message


def link_tool_result(message, pending):
    call_id = message.get("tool_call_id")
    if not call_id:
        candidates = [
            key
            for key, name in pending.items()
            if not message.get("name") or name == message["name"]
        ]
        if len(candidates) != 1:
            raise ValueError("Tool result has no unambiguous original call ID")
        call_id = candidates[0]
    if not isinstance(call_id, str) or call_id not in pending:
        raise ValueError("Orphan or duplicate tool result")
    name = pending.pop(call_id)
    if message.get("name") and message["name"] != name:
        raise ValueError("Tool result name disagrees with its call ID")
    message["tool_call_id"] = call_id
    # Ark uses tool_call_id; the original name remains in the source checkpoint.
    message.pop("name", None)


def normalize_source(row):  # noqa: C901 -- Validate every original tool transition.
    if not isinstance(row, dict):
        raise ValueError("Each source row must be an object")
    tools = normalize_tools(row.get("tools"))
    raw_messages = decoded(row.get("messages"))
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("Expected a non-empty messages array")
    messages, positions, pending = [], [], {}
    for index, raw in enumerate(raw_messages):
        message = normalize_message(raw, tools, index)
        role = message["role"]
        if role == "tool":
            link_tool_result(message, pending)
        elif pending:
            raise ValueError("Missing tool results before the next conversation turn")
        if role == "assistant":
            if not messages or messages[-1]["role"] not in {"user", "tool"}:
                raise ValueError(
                    "Assistant must follow a user or completed tool results"
                )
            positions.append(index)
            for call in message.get("tool_calls", []):
                pending[call["id"]] = call["function"]["name"]
        if role == "system" and messages:
            raise ValueError("System message must precede the conversation")
        messages.append(message)
    if not positions:
        raise ValueError("Assistant-prefix mode needs an original assistant position")
    metadata = decoded(row.get("metadata") or {})
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    for source_id in (row.get("id"), row.get("uuid"), metadata.get("uuid")):
        if source_id is not None and source_id != "":
            break
    else:
        source_id = hashlib.sha256(dumps(row).encode()).hexdigest()
    parallel = row.get("parallel_tool_calls")
    if parallel is not None and type(parallel) is not bool:
        raise ValueError("parallel_tool_calls must be boolean")
    return str(source_id), messages, tools, positions, parallel


def request_prefix(messages, index, *, thinking, has_tools=False):
    """V4 tool prompts retain all history reasoning; plain chat drops old turns."""
    prefix = [dict(message) for message in messages[:index]]
    last_user = max(i for i, message in enumerate(prefix) if message["role"] == "user")
    for position, message in enumerate(prefix):
        if not thinking or (not has_tools and position < last_user):
            message.pop("reasoning_content", None)
    return prefix


def parse_response(data, tools):  # noqa: C901 -- Validate all terminal response forms.
    choices = data.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("Expected exactly one response choice")
    choice = choices[0]
    if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
        raise ValueError("Missing assistant response")
    reason = choice.get("finish_reason")
    if reason not in {"stop", "tool_calls", "length", "content_filter"}:
        raise ValueError(f"Unsupported finish_reason: {reason!r}")
    # A truncated JSON call is saved in the checkpoint, never repaired into a label.
    if reason in {"length", "content_filter"}:
        return None, {"length": "length", "content_filter": "filtered"}[reason]
    raw = choice["message"]
    if raw.get("role", "assistant") != "assistant":
        raise ValueError("Response role must be assistant")
    content = raw.get("content")
    message = {"role": "assistant", "content": "" if content is None else content}
    if not isinstance(message["content"], str):
        raise ValueError("Response content must be text")
    if raw.get("reasoning_content") is not None:
        if not isinstance(raw["reasoning_content"], str):
            raise ValueError("Response reasoning_content must be text")
        message["reasoning_content"] = raw["reasoning_content"]
    if reason == "tool_calls":
        message["tool_calls"] = normalize_calls(raw.get("tool_calls"), tools)
    elif raw.get("tool_calls") or not message["content"].strip():
        raise ValueError("stop requires non-empty text and no tool calls")
    return message, "complete"


class PrefixCheckpoint:
    """Store each source once and checkpoint each assistant position separately."""

    mode = "assistant-prefix"

    def __init__(self, path, identity):
        self.identity = identity
        with initialize_checkpoint(path, identity) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS prefix_sources ("
                "id TEXT PRIMARY KEY, messages TEXT, tools TEXT, "
                "parallel INTEGER, raw TEXT)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS prefix_samples ("
                "ordinal INTEGER PRIMARY KEY, source_id TEXT, assistant_index INTEGER, "
                "status TEXT DEFAULT 'pending', assistant TEXT, response TEXT, "
                "received_at TEXT, error TEXT, UNIQUE(source_id, assistant_index))"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS rejected_sources ("
                "line INTEGER PRIMARY KEY, error TEXT, raw TEXT)"
            )
            columns = {
                row[1] for row in db.execute("PRAGMA table_info(prefix_samples)")
            }
            if "account_id" not in columns:
                db.execute("ALTER TABLE prefix_samples ADD COLUMN account_id TEXT")
        self.db = db

    def ingest(self, path, limit):
        ids = set()
        selected = 0
        with self.db, Path(path).open(encoding="utf-8-sig") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                if limit is not None and selected >= limit:
                    break
                selected += 1
                try:
                    row = json.loads(line)
                    source_id, messages, tools, positions, parallel = normalize_source(
                        row
                    )
                    if source_id in ids:
                        raise ValueError("Duplicate source ID")
                    raw = dumps(row)
                except (TypeError, ValueError) as exc:
                    if self.identity.get("invalid_source") == "skip":
                        self.db.execute(
                            "INSERT OR IGNORE INTO rejected_sources VALUES (?, ?, ?)",
                            (line_number, str(exc), line),
                        )
                        continue
                    raise ValueError(f"Input line {line_number}: {exc}") from exc
                ids.add(source_id)
                # Older checkpoints stored numeric ID 0 under a fallback UUID
                # or hash. Keep its existing positions and paid responses.
                if (
                    source_id == "0"
                    and self.db.execute(
                        "SELECT 1 FROM prefix_sources WHERE raw=? LIMIT 1", (raw,)
                    ).fetchone()
                ):
                    continue
                self.db.execute(
                    "INSERT OR IGNORE INTO prefix_sources VALUES (?, ?, ?, ?, ?)",
                    (
                        source_id,
                        dumps(messages),
                        dumps(tools),
                        parallel,
                        raw,
                    ),
                )
                self.db.executemany(
                    "INSERT OR IGNORE INTO prefix_samples "
                    "(source_id, assistant_index) "
                    "VALUES (?, ?)",
                    ((source_id, index) for index in positions),
                )

    def counts(self):
        return dict(
            self.db.execute(
                "SELECT status, COUNT(*) FROM prefix_samples GROUP BY status"
            )
        )

    def pending_ids(self):
        # Keyset iteration bounds memory even for millions of assistant positions.
        ordinal = 0
        while True:
            row = self.db.execute(
                "SELECT ordinal FROM prefix_samples WHERE ordinal > ? "
                "AND status='pending' ORDER BY ordinal LIMIT 1",
                (ordinal,),
            ).fetchone()
            if row is None:
                return
            ordinal = row[0]
            yield ordinal

    def load(self, ordinal):
        source_id, index, messages, tools, parallel = self.db.execute(
            "SELECT s.source_id, s.assistant_index, c.messages, c.tools, c.parallel "
            "FROM prefix_samples s JOIN prefix_sources c ON s.source_id=c.id "
            "WHERE s.ordinal=?",
            (ordinal,),
        ).fetchone()
        return source_id, index, json.loads(messages), json.loads(tools), parallel

    def payload(self, ordinal, parameters):
        _, index, messages, tools, parallel = self.load(ordinal)
        prefix = request_prefix(
            messages,
            index,
            thinking=parameters["thinking"]["type"] == "enabled",
            has_tools=bool(tools),
        )
        payload = {**parameters, "messages": prefix}
        if tools:
            payload["tools"] = tools
            if parallel is not None and "parallel_tool_calls" not in parameters:
                payload["parallel_tool_calls"] = bool(parallel)
        else:
            payload.pop("parallel_tool_calls", None)
        return payload

    def save_response(self, ordinal, data):
        _, _, _, tools, _ = self.load(ordinal)
        error = None
        try:
            assistant, status = parse_response(data, tools)
        except (ValueError, TypeError) as exc:
            assistant, status, error = None, "invalid", str(exc)
        with self.db:
            self.db.execute(
                "UPDATE prefix_samples SET status=?, assistant=?, response=?, "
                "received_at=?, error=?, account_id=? WHERE ordinal=?",
                (
                    status,
                    dumps(assistant),
                    dumps(data),
                    datetime.now(timezone.utc).isoformat(),
                    error,
                    getattr(data, "account_id", None),
                    ordinal,
                ),
            )

    def export(self, output, identity):
        counts = self.counts()
        summary = {
            status: counts.get(status, 0)
            for status in ("pending", "complete", "length", "filtered", "invalid")
        }
        summary["samples"] = sum(counts.values())
        summary["conversations"] = self.db.execute(
            "SELECT COUNT(*) FROM prefix_sources"
        ).fetchone()[0]
        summary["rejected_source_conversations"] = self.db.execute(
            "SELECT COUNT(*) FROM rejected_sources"
        ).fetchone()[0]
        summary["generations"] = summary["samples"] - summary["pending"]
        summary["length_generations"] = summary["length"]
        summary["length_generation_rate"] = (
            summary["length"] / summary["generations"]
            if summary["generations"]
            else None
        )
        summary.update(prompt_tokens=0, completion_tokens=0, tool_call_generations=0)
        with jsonl_writer(output, dumps) as write:
            for (
                ordinal,
                source_id,
                index,
                status,
                encoded_assistant,
                response,
                received_at,
                account_id,
            ) in self.db.execute(
                "SELECT ordinal, source_id, assistant_index, status, "
                "assistant, response, received_at, account_id "
                "FROM prefix_samples WHERE status != 'pending' ORDER BY ordinal"
            ):
                data = json.loads(response)
                add_token_counts(summary, data)
                if status != "complete":
                    continue
                assistant = json.loads(encoded_assistant)
                summary["tool_call_generations"] += bool(assistant.get("tool_calls"))
                payload = self.payload(ordinal, identity["request_parameters"])
                source = {
                    **identity["source"],
                    "input_sha256": identity["input_sha256"],
                    "id": source_id,
                    "assistant_index": index,
                }
                sample_id = hashlib.sha256(dumps(source).encode()).hexdigest()
                write(
                    {
                        "id": sample_id,
                        "messages": [*payload["messages"], assistant],
                        "tools": payload.get("tools", []),
                        "metadata": {
                            "mode": self.mode,
                            "status": status,
                            "source": source,
                            "target_message_index": len(payload["messages"]),
                            "endpoint": identity["endpoint"],
                            "request_parameters": {
                                key: value
                                for key, value in payload.items()
                                if key not in {"messages", "tools"}
                            },
                            "response": data,
                            "received_at": received_at,
                            "account_id": account_id,
                            "token_ids_verified": False,
                            "prefix_origin": "original-dataset",
                        },
                    }
                )
        self.export_rejections(Path(str(output) + ".rejected.jsonl"))
        return summary

    def export_rejections(self, output):
        """Keep excluded source/response records easy to inspect without SQL."""
        with jsonl_writer(output, dumps) as write:
            for line, error, raw in self.db.execute(
                "SELECT line, error, raw FROM rejected_sources ORDER BY line"
            ):
                write(
                    {
                        "kind": "source",
                        "line": line,
                        "error": error,
                        "raw": raw,
                    }
                )
            for source_id, index, status, error, response in self.db.execute(
                "SELECT source_id, assistant_index, status, error, response "
                "FROM prefix_samples WHERE status IN ('invalid','length','filtered') "
                "ORDER BY ordinal"
            ):
                write(
                    {
                        "kind": "generation",
                        "source_id": source_id,
                        "assistant_index": index,
                        "status": status,
                        "error": error,
                        "response": json.loads(response),
                    }
                )
