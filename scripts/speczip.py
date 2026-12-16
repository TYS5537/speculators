"""Calibrate SpecZip and transcode an existing BF16 hidden-state cache."""

from __future__ import annotations

import argparse
import json
import random
import re
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import torch
from hs_connectors.speczip import SpecZipCodec, tensor_sha256
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tqdm import tqdm

if TYPE_CHECKING:
    from collections.abc import Iterator


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="BF16 HS cache")
    parser.add_argument("--output-dir", type=Path, required=True, help="New HS cache")
    parser.add_argument("--device", default="cpu", help="Encoding device (default cpu)")
    parser.add_argument("--codec", type=Path, help="Reuse a fitted speczip.safetensors")
    parser.add_argument(
        "--teacher-compression",
        choices=("bf16", "fp8"),
        help=(
            "Store the final teacher slot in BF16 or lossy per-token FP8. "
            "New fits default to BF16. Reused codecs retain their mode unless "
            "overridden for a fresh output directory."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse the output codec and verify existing files before continuing",
    )
    fit = parser.add_argument_group("Calibration on BF16 training data")
    fit.add_argument("--fit-only", action="store_true", help="Only write the codec")
    fit.add_argument(
        "--ratio", type=float, help="Target auxiliary HS ratio (default 16)"
    )
    fit.add_argument(
        "--calibration-tokens",
        type=int,
        help="Token cap across deterministically shuffled documents (default 131072)",
    )
    fit.add_argument(
        "--escape-fraction",
        type=float,
        help="Target fraction of exact auxiliary rows (default 0.0012)",
    )
    args = parser.parse_args(argv)
    if args.input_dir.resolve() == args.output_dir.resolve():
        parser.error("Input and output directories must differ")
    if args.resume or args.codec:
        settings = (args.calibration_tokens, args.ratio, args.escape_fraction)
        if args.fit_only or any(value is not None for value in settings):
            parser.error("Omit calibration options when using --resume or --codec")
    if args.calibration_tokens is not None and args.calibration_tokens < 2:  # noqa: PLR2004
        parser.error("--calibration-tokens must be at least 2")
    return args


def _indices(directory: Path) -> set[int]:
    return {
        int(match[1])
        for path in directory.iterdir()
        if (match := re.fullmatch(r"hs_(0|[1-9][0-9]*)\.safetensors", path.name))
    }


def _read(path: Path) -> dict[str, torch.Tensor]:
    raw = load_file(path)
    if not {"hidden_states", "token_ids"} <= raw.keys():
        raise ValueError(f"{path} must contain hidden_states and token_ids")
    hs = raw["hidden_states"]
    if hs.dtype != torch.bfloat16 or "hidden_states_scales" in raw:
        raise ValueError(f"Expected uncompressed BF16 hidden states in {path}")
    if not hs.ndim or raw["token_ids"].shape != (len(hs),):
        raise ValueError(f"Invalid token alignment in {path}")
    return raw


def _calibration_batches(
    directory: Path, indices: list[int], limit: int
) -> Iterator[torch.Tensor]:
    remaining = limit
    for idx in indices:
        hs = _read(directory / f"hs_{idx}.safetensors")["hidden_states"]
        batch = hs[:remaining]
        yield from batch.split(256)
        remaining -= len(batch)
        if remaining == 0:
            break


@contextmanager
def _publish(path: Path) -> Iterator[Path]:
    """Publish complete files only. A concurrent writer cannot be overwritten."""
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        yield temporary
        path.hardlink_to(temporary)
    finally:
        temporary.unlink(missing_ok=True)


def _prepare_codec(
    args: argparse.Namespace, indices: set[int], path: Path
) -> SpecZipCodec:
    if args.codec:
        codec = SpecZipCodec.load(args.codec)
        if (
            args.teacher_compression
            and args.teacher_compression != codec.teacher_compression
        ):
            codec = replace(codec, teacher_compression=args.teacher_compression)
    if args.resume:
        output_codec = SpecZipCodec.load(path)
        if (
            args.teacher_compression
            and args.teacher_compression != output_codec.teacher_compression
        ):
            raise ValueError("--teacher-compression does not match the output codec")
        if args.codec and not torch.equal(output_codec.codec_id, codec.codec_id):
            raise ValueError("--codec does not match the output codec")
        return output_codec
    if not args.codec:
        order = sorted(indices)
        random.Random(0).shuffle(order)
        batches = partial(
            _calibration_batches,
            args.input_dir,
            order,
            args.calibration_tokens or 131072,
        )
        codec = SpecZipCodec.fit(
            batches,
            ratio=16.0 if args.ratio is None else args.ratio,
            teacher_compression=args.teacher_compression or "bf16",
            escape_fraction=0.0012
            if args.escape_fraction is None
            else args.escape_fraction,
        )
    with _publish(path) as temporary:
        codec.save(temporary)
    return codec


def _verify(
    path: Path, sample: dict[str, torch.Tensor], codec: SpecZipCodec
) -> dict[str, torch.Tensor]:
    with safe_open(path, framework="pt") as f:
        metadata = f.metadata() or {}
        keys = f.keys()
        packed = {key: f.get_tensor(key) for key in keys}
    if (
        "speczip_id" not in packed
        or not torch.equal(packed["speczip_id"], codec.codec_id.cpu())
        or "token_ids" not in packed
        or not torch.equal(packed["token_ids"], sample["token_ids"])
        or metadata.get("source_sha256") != tensor_sha256(sample)
        or metadata.get("encoded_sha256") != tensor_sha256(packed)
    ):
        raise ValueError(f"Stale or corrupt SpecZip cache file: {path}")
    return packed


def _transcode(
    args: argparse.Namespace, codec: SpecZipCodec, indices: set[int], existing: set[int]
) -> dict:
    codec.to(args.device)
    source_bytes = cache_bytes = plain_aux = packed_aux = tokens = escaped = 0
    plain_teacher = packed_teacher = 0
    # Verify all existing entries before publishing any new files.
    order = chain(sorted(existing), sorted(indices - existing))
    for idx in tqdm(order, total=len(indices), unit="file"):
        name = f"hs_{idx}.safetensors"
        source, target = args.input_dir / name, args.output_dir / name
        sample = _read(source)
        if idx in existing:
            packed = _verify(target, sample, codec)
        else:
            packed = codec.encode(sample, device=args.device)
            metadata = {
                "source_sha256": tensor_sha256(sample),
                "encoded_sha256": tensor_sha256(packed),
            }
            with _publish(target) as temporary:
                save_file(packed, temporary, metadata=metadata)
        source_bytes += source.stat().st_size
        cache_bytes += target.stat().st_size
        tokens += len(sample["token_ids"])
        escaped += len(packed["speczip_indices"])
        plain_aux += sample["hidden_states"][:, :-1].nbytes
        packed_aux += sum(
            packed[k].nbytes
            for k in ("speczip_codes", "speczip_indices", "speczip_rows")
        )
        plain_teacher += sample["hidden_states"][:, -1].nbytes
        packed_teacher += packed["speczip_teacher"].nbytes
        if "speczip_teacher_scales" in packed:
            packed_teacher += packed["speczip_teacher_scales"].nbytes
    return {
        "files": len(indices),
        "skipped": len(existing),
        "tokens": tokens,
        "escaped_tokens": escaped,
        "input_bytes": source_bytes,
        "cache_bytes": cache_bytes,
        "auxiliary_ratio": plain_aux / packed_aux if packed_aux else None,
        "teacher_bytes": packed_teacher,
        "teacher_ratio": plain_teacher / packed_teacher if packed_teacher else None,
        "cache_ratio": source_bytes / cache_bytes,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    indices = _indices(args.input_dir)
    if not indices:
        raise ValueError(f"No hs_<index>.safetensors files in {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "speczip.safetensors"
    existing = _indices(args.output_dir)
    if not args.resume and (existing or path.exists()):
        raise FileExistsError("Select a fresh output directory or use --resume")
    if existing - indices:
        raise ValueError("Output contains cache files absent from the input directory")
    codec = _prepare_codec(args, indices, path)
    summary = {
        "codec": str(path),
        "codec_id": bytes(codec.codec_id.tolist()).hex(),
        "codec_bytes": path.stat().st_size,
        "target_ratio": codec.ratio,
        "teacher_compression": codec.teacher_compression,
        "code_bytes_per_ordinary_token": codec.row_bytes,
        "dimensions": codec.mean.numel(),
        "kept_directions": codec.bits.numel(),
    }
    if not args.fit_only:
        stats = _transcode(args, codec, indices, existing)
        total = stats["cache_bytes"] + path.stat().st_size
        stats.update(output_bytes=total, total_ratio=stats["input_bytes"] / total)
        summary.update(stats)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
