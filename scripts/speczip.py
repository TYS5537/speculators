"""Calibrate SpecZip and transcode an existing BF16 hidden-state cache."""

from __future__ import annotations

import argparse
import json
import random
import sys
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from itertools import chain
from pathlib import Path
from threading import Event, Thread
from typing import TYPE_CHECKING

import torch
from hs_connectors.cache_io import atomic_publish, cache_indices
from hs_connectors.speczip import SpecZipCodec, tensor_sha256
from hs_connectors.topk_projection import TopKProjector
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tqdm import tqdm

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="BF16 HS cache")
    parser.add_argument("--output-dir", type=Path, required=True, help="New HS cache")
    parser.add_argument("--device", default="cpu", help="Encoding device (default cpu)")
    parser.add_argument("--codec", type=Path, help="Reuse a fitted speczip.safetensors")
    parser.add_argument(
        "--teacher-compression",
        choices=("bf16", "fp8", "topk"),
        help=(
            "Store BF16, per-token FP8 or adaptive Top-K probabilities plus tail. "
            "New fits default to BF16. Reused codecs retain their mode unless "
            "overridden for a fresh output directory."
        ),
    )
    parser.add_argument(
        "--teacher-model",
        type=Path,
        help="Local target checkpoint providing the final norm and LM head for topk.",
    )
    parser.add_argument(
        "--teacher-threshold",
        type=float,
        help="Minimum retained probability mass for topk (default 0.999).",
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
    if args.teacher_threshold is not None and not 0 < args.teacher_threshold <= 1:
        parser.error("--teacher-threshold must be in (0, 1]")
    return args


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


def _calibration_size(directory: Path, indices: list[int], limit: int) -> int:
    """Count the shuffled prefix from headers without loading the HS payloads."""
    total = 0
    for idx in indices:
        path = directory / f"hs_{idx}.safetensors"
        with safe_open(path, framework="pt") as f:
            if not {"hidden_states", "token_ids"}.issubset(f.keys()):
                raise ValueError(f"{path} must contain hidden_states and token_ids")
            shape = f.get_slice("hidden_states").get_shape()
            if not shape:
                raise ValueError(f"Invalid token alignment in {path}")
            total += shape[0]
        if total >= limit:
            return limit
    return total


@contextmanager
def _fit_progress(
    total: int, stage: str, by_token: bool
) -> Iterator[Callable[[int], None] | None]:
    """Keep stdout reserved for the JSON summary, including in --fit-only mode."""
    interactive = sys.stderr.isatty()
    if by_token:
        with tqdm(
            desc=stage,
            total=total,
            unit="tok",
            mininterval=0.25 if interactive else 10,
        ) as bar:
            yield bar.update
        return

    # PyTorch exposes no fractional progress for eigh or SVD. Refresh elapsed
    # time in place on a terminal, with fewer updates in redirected logs.
    with tqdm(desc=stage, bar_format="{desc} [{elapsed} elapsed]") as bar:
        stop = Event()

        def refresh():
            while not stop.wait(1 if interactive else 30):
                bar.refresh()

        timer = Thread(target=refresh, name="speczip-fit-timer", daemon=True)
        timer.start()
        try:
            yield None
            bar.set_description_str(f"{stage} done", refresh=False)
        finally:
            stop.set()
            timer.join()


def _teacher_options(args, base=None):
    mode = args.teacher_compression or (base.teacher_compression if base else "bf16")
    if mode != "topk":
        if args.teacher_threshold is not None or args.teacher_model is not None:
            raise ValueError("--teacher-model and --teacher-threshold require topk")
        return {
            "teacher_compression": mode,
            "teacher_vocab_size": 0,
            "teacher_threshold": 0.999,
        }
    if not args.teacher_model:
        raise ValueError("Top-K encoding requires --teacher-model")
    config = json.loads(
        (args.teacher_model / "config.json").read_text(encoding="utf-8")
    )
    if (
        base
        and base.teacher_compression == "topk"
        and base.teacher_vocab_size != config["vocab_size"]
    ):
        raise ValueError("Teacher model vocabulary does not match the codebook")
    return {
        "teacher_compression": mode,
        "teacher_vocab_size": config["vocab_size"],
        "teacher_threshold": args.teacher_threshold
        or (base.teacher_threshold if base else 0.999),
    }


def _prepare_codec(
    args: argparse.Namespace, indices: set[int], path: Path
) -> SpecZipCodec:
    codec = SpecZipCodec.load(args.codec) if args.codec else None
    if args.resume:
        output_codec = SpecZipCodec.load(path)
        if (
            args.teacher_compression
            and args.teacher_compression != output_codec.teacher_compression
        ):
            raise ValueError("--teacher-compression does not match the output codec")
        if args.teacher_threshold is not None and (
            output_codec.teacher_compression != "topk"
            or args.teacher_threshold != output_codec.teacher_threshold
        ):
            raise ValueError("--teacher-threshold does not match the output codec")
        if args.teacher_model and output_codec.teacher_compression != "topk":
            raise ValueError("--teacher-model requires topk")
        if codec is not None and args.teacher_compression:
            # Reuse the saved supervision settings when the caller only
            # repeats the auxiliary codebook and mode, without a threshold.
            codec = replace(
                codec,
                teacher_compression=output_codec.teacher_compression,
                teacher_threshold=output_codec.teacher_threshold,
                teacher_vocab_size=output_codec.teacher_vocab_size,
            )
        if codec is not None and not torch.equal(output_codec.codec_id, codec.codec_id):
            raise ValueError("--codec does not match the output codec")
        return output_codec
    options = _teacher_options(args, codec)
    if codec is None:
        order = sorted(indices)
        random.Random(0).shuffle(order)
        limit = args.calibration_tokens or 131072
        total = _calibration_size(args.input_dir, order, limit)
        batches = partial(_calibration_batches, args.input_dir, order, limit)
        codec = SpecZipCodec.fit(
            batches,
            progress=partial(_fit_progress, total),
            ratio=16.0 if args.ratio is None else args.ratio,
            **options,
            escape_fraction=0.0012
            if args.escape_fraction is None
            else args.escape_fraction,
        )
    else:
        codec = replace(codec, **options)
    print(f"Saving SpecZip codebook to {path}", file=sys.stderr, flush=True)
    with atomic_publish(path) as temporary:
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
    encoder = None
    projector = None
    retained = max_k = 0
    tail_mass = 0.0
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
            # A complete resume only verifies hashes and needs no accelerator.
            if encoder is None:
                encoder = codec.to(args.device)
                if codec.teacher_compression == "topk":
                    if not args.teacher_model:
                        raise ValueError("Top-K encoding requires --teacher-model")
                    projector = TopKProjector.from_pretrained(
                        args.teacher_model, device=args.device
                    )
            packed = encoder.encode(sample, teacher_projector=projector)
            metadata = {
                "source_sha256": tensor_sha256(sample),
                "encoded_sha256": tensor_sha256(packed),
            }
            with atomic_publish(target) as temporary:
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
        packed_teacher += sum(
            v.nbytes for k, v in packed.items() if k.startswith("speczip_teacher")
        )
        if codec.teacher_compression == "topk" and len(packed["token_ids"]):
            retained += packed["speczip_teacher_ids"].numel()
            max_k = max(max_k, int(packed["speczip_teacher_offsets"].diff().max()))
            tail_mass += packed["speczip_teacher_tail"].double().sum().item()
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
        **(
            {
                "mean_k": retained / tokens,
                "max_k": max_k,
                "mean_tail_mass": tail_mass / tokens,
            }
            if codec.teacher_compression == "topk" and tokens
            else {}
        ),
        "cache_ratio": source_bytes / cache_bytes,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    indices = cache_indices(args.input_dir)
    if not indices:
        raise ValueError(f"No hs_<index>.safetensors files in {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "speczip.safetensors"
    existing = cache_indices(args.output_dir)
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
    if codec.teacher_compression == "topk":
        summary["teacher_threshold"] = codec.teacher_threshold
        summary["teacher_vocab_size"] = codec.teacher_vocab_size
    if not args.fit_only:
        stats = _transcode(args, codec, indices, existing)
        total = stats["cache_bytes"] + path.stat().st_size
        stats.update(output_bytes=total, total_ratio=stats["input_bytes"] / total)
        summary.update(stats)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
