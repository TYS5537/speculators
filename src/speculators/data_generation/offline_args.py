"""Shared options for the two offline hidden-state generation entrypoints."""

import argparse
from pathlib import Path

from speculators.data_generation.vllm_client import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_REQUEST_TIMEOUT,
)

QWEN_4B_CACHE = Path("zipped_hs/qwen3_4b_700k")


def validate_options(args) -> None:
    if args.concurrency < 1:
        raise ValueError("--concurrency must be >= 1")
    if not 0 <= args.rank < args.world_size:
        raise ValueError("--rank must be in range [0, world_size)")


def parse_args(argv: list[str] | None = None, *, prog: str | None = None):
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Generate offline hidden states from a running vLLM server.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", help="Check the model name reported by the server.")
    parser.add_argument(
        "--endpoint",
        default="http://localhost:8000/v1",
        help="vLLM extraction endpoint.",
    )
    parser.add_argument(
        "--preprocessed-data",
        default="./output",
        help="Dataset created by prepare-data.",
    )
    parser.add_argument("--max-samples", type=int, help="Limit the dataset prefix.")
    parser.add_argument(
        "--output",
        help=(
            "Output directory. The Qwen3-4B 700K SpecZip recipe defaults to "
            f"./{QWEN_4B_CACHE.as_posix()}/ in the working directory. Other runs "
            "default to <preprocessed-data>/hidden_states."
        ),
    )
    parser.add_argument(
        "--speczip-codec",
        metavar="PATH",
        help="Accept only packed responses and install the producer's codebook.",
    )
    parser.add_argument(
        "--concurrency", type=int, default=32, help="Maximum concurrent vLLM requests."
    )
    parser.add_argument(
        "--validate-outputs",
        action="store_true",
        help="Check token IDs, lengths and hidden states for new and existing rows.",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT,
        help="Timeout in seconds per vLLM request.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help="Maximum retry attempts per request.",
    )
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="Stop on the first sample failure after retries.",
    )
    parser.add_argument(
        "--max-consecutive-errors",
        type=int,
        help="Stop after this many consecutive failures. Defaults to --concurrency "
        "and is ignored with --fail-on-error.",
    )
    parser.add_argument(
        "--world-size", type=int, default=1, help="Number of generation nodes."
    )
    parser.add_argument("--rank", type=int, default=0, help="Zero-based node index.")
    args = parser.parse_args(argv)
    try:
        validate_options(args)
    except ValueError as exc:
        parser.error(str(exc))
    return args
