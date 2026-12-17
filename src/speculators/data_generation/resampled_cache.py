"""Publish regenerated conversations and their already verified HS in lockstep."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
from datasets import Dataset, Features, List, Value, load_from_disk
from datasets.arrow_writer import ArrowWriter
from hs_connectors.cache_io import atomic_publish, cache_indices
from hs_connectors.speczip import SpecZipCodec

_FEATURES = Features(
    {
        "id": Value("string"),
        "primary_id": Value("string"),
        "input_ids": List(Value("int64")),
        "loss_mask": List(Value("int64")),
        "seq_len": Value("int64"),
    }
)


def _publish_json(path: Path, value: dict) -> None:
    with atomic_publish(path) as temporary:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _file_stamp(path: Path) -> list[int]:
    info = path.stat()
    return [info.st_size, info.st_mtime_ns, info.st_ino]


def _check_count(actual: int, expected: int | None) -> None:
    if expected is not None and actual != expected:
        raise ValueError(f"Expected {expected} conversations, found {actual} commits")


class ResampledCache:
    """Stage one immutable manifest per completed input conversation.

    The caller owns the run lock and joins all generation workers before finish.
    Each validated HS file stays under .work. Final rows are hard links in
    input order, independent of the workers' completion order.
    """

    def __init__(self, root: Path, *, identity: dict, codec_path: Path | None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.codec = SpecZipCodec.load(codec_path) if codec_path else None
        self._backend = "speczip" if self.codec is not None else "file"
        run = {
            "version": 1,
            "identity": identity,
            "codec_id": bytes(self.codec.codec_id.tolist()).hex()
            if self.codec
            else None,
        }
        marker = self.root / "identity.json"
        if marker.exists():
            if _read_json(marker) != json.loads(json.dumps(run)):
                raise ValueError(
                    f"Incompatible run identity or codebook in {self.root}"
                )
        elif any(self.root.iterdir()):
            raise FileExistsError(f"Expected an empty output directory: {self.root}")
        else:
            _publish_json(marker, run)
        self._work = self.root / ".work"
        self._commits = self._work / "commits"
        self._commits.mkdir(parents=True, exist_ok=True)
        self._prepared = self._work / "prepared"
        self._ready = self.root / "ready.json"

    def _source(self, row: dict) -> Path:
        path = (self._work / row["hs_path"]).resolve(strict=True)
        if not path.is_relative_to(self._work) or _file_stamp(path) != row["stamp"]:
            raise ValueError(f"Regenerated HS file changed after validation: {path}")
        return path

    def contains(self, idx: int, primary_id: str) -> bool:
        """Detect reordered source data and missing HS before skipping a row."""
        path = self._commits / f"{idx}.json"
        if not path.exists():
            return False
        record = _read_json(path)
        if record["primary_id"] != primary_id or record["idx"] != idx:
            raise ValueError(f"Source conversation changed at index {idx}")
        for row in record["samples"]:
            self._source(row)
        return True

    def _row(self, primary_id: str, sample: dict) -> dict:
        ids, mask = sample["input_ids"], sample["loss_mask"]
        if not ids or len(ids) != len(mask) or not any(mask):
            raise ValueError("Expected aligned input_ids and supervised loss_mask")
        if sample["primary_id"] != primary_id:
            raise ValueError("Sample does not belong to this conversation")
        source = Path(sample["hs_path"]).resolve(strict=True)
        if not source.is_file() or not source.is_relative_to(self._work):
            raise ValueError(f"Expected a staged HS file inside {self._work}")
        return {
            "id": sample["id"],
            "metadata": sample["metadata"],
            "input_ids": ids,
            "loss_mask": mask,
            "hs_path": source.relative_to(self._work).as_posix(),
            "stamp": _file_stamp(source),
        }

    def commit(self, idx: int, primary_id: str, samples: list[dict]) -> None:
        """Publish all turns at once. Never replace a previously committed turn."""
        if self._ready.exists() or self._prepared.exists():
            raise FileExistsError("Cannot append to a finalized resampling run")
        if idx < 0 or not samples:
            raise ValueError(
                "Expected a non-negative index and a complete conversation"
            )
        rows = [self._row(primary_id, sample) for sample in samples]
        if len({row["hs_path"] for row in rows}) != len(rows):
            raise ValueError("Two turns reference the same HS file")
        _publish_json(
            self._commits / f"{idx}.json",
            {"idx": idx, "primary_id": primary_id, "samples": rows},
        )

    def _build(self, scratch: Path, expected_conversations: int | None) -> None:
        # Sort only source indices, never the token sequences or the HS payloads.
        with os.scandir(self._commits) as entries:
            indices = sorted(
                int(entry.name[:-5])
                for entry in entries
                if entry.name.endswith(".json")
            )
        _check_count(len(indices), expected_conversations)
        if not indices:
            raise ValueError("No completed conversations to publish")
        stage = scratch / "bundle"
        cache = stage / "hidden_states"
        cache.mkdir(parents=True)
        if self.codec is not None:
            self.codec.save(cache / "speczip.safetensors")

        # Let datasets write its own metadata and an empty shard. Give this run
        # a fresh fingerprint, then stream rows directly into that shard once.
        data = stage / "data"
        template = Dataset(
            _FEATURES.arrow_schema.empty_table(), fingerprint=uuid4().hex
        )
        template.with_format("torch").save_to_disk(str(data), num_shards=1)
        (stream,) = data.glob("*.arrow")
        frequency: Counter[int] = Counter()
        count = 0
        max_seq_len = 0
        replays = 0
        with ArrowWriter(
            features=_FEATURES, path=str(stream), writer_batch_size=128
        ) as writer:
            for idx in indices:
                record = _read_json(self._commits / f"{idx}.json")
                if record["idx"] != idx:
                    raise ValueError(f"Unexpected source index in commit {idx}")
                for row in record["samples"]:
                    source = self._source(row)
                    (cache / f"hs_{count}.safetensors").hardlink_to(source)
                    ids, mask = row["input_ids"], row["loss_mask"]
                    max_seq_len = max(max_seq_len, len(ids))
                    replays += int(row["metadata"].get("replayed", False))
                    writer.write(
                        {
                            "id": row["id"],
                            "primary_id": record["primary_id"],
                            "input_ids": ids,
                            "loss_mask": mask,
                            "seq_len": len(ids),
                        }
                    )
                    frequency.update(t for t, m in zip(ids, mask, strict=True) if m)
                    count += 1
            writer.finalize()
        torch.save(dict(frequency), data / "token_freq.pt")
        _publish_json(
            stage / "ready.json",
            {
                "backend": self._backend,
                "rows": count,
                "conversations": len(indices),
                "max_seq_len": max_seq_len,
                "replays": replays,
            },
        )
        stage.rename(self._prepared)

    def finish(self, expected_conversations: int | None = None) -> int:
        """Seal the run and resume an interrupted two-directory publication."""
        if not self._prepared.exists():
            if any(
                (self.root / p).exists()
                for p in ("data", "hidden_states", "ready.json")
            ):
                raise FileExistsError(f"Unexpected outputs in {self.root}")
            with TemporaryDirectory(dir=self._work) as scratch:
                self._build(Path(scratch), expected_conversations)

        complete = self._prepared / "ready.json"
        summary = _read_json(complete)
        _check_count(summary["conversations"], expected_conversations)
        for name in ("data", "hidden_states"):
            source, target = self._prepared / name, self.root / name
            if source.exists():
                if target.exists():
                    raise FileExistsError(f"Refusing to replace {target}")
                source.rename(target)
            elif not target.is_dir():
                raise FileNotFoundError(f"Missing published directory {target}")
        if not self._ready.exists():
            self._ready.hardlink_to(complete)
        elif not self._ready.samefile(complete):
            raise ValueError(f"Unexpected completion marker {self._ready}")
        return summary["rows"]

    def verify_ready(self) -> int:
        """Check a completed bundle without starting a server or loading HS rows."""
        if not self._ready.samefile(self._prepared / "ready.json"):
            raise ValueError(f"Unexpected completion marker {self._ready}")
        summary = _read_json(self._ready)
        count = summary["rows"]
        data = self.root / "data"
        cache = self.root / "hidden_states"
        if summary["backend"] != self._backend or count < 1:
            raise ValueError(f"Invalid completion summary {self._ready}")
        if not (data / "token_freq.pt").is_file():
            raise FileNotFoundError(data / "token_freq.pt")
        if len(load_from_disk(str(data), keep_in_memory=False)) != count:
            raise ValueError(f"Expected {count} Arrow rows in {data}")
        indices = cache_indices(cache)
        if len(indices) != count or max(indices) != count - 1:
            raise ValueError(f"Expected {count} contiguous HS files in {cache}")
        codebook = cache / "speczip.safetensors"
        if self.codec is not None:
            if not torch.equal(
                SpecZipCodec.load(codebook).codec_id, self.codec.codec_id
            ):
                raise ValueError(f"Incompatible SpecZip codebook {codebook}")
        elif codebook.exists():
            raise ValueError(f"Unexpected SpecZip codebook {codebook}")
        return count
