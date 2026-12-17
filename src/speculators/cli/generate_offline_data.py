"""
Offline Hidden States Generation Pipeline

This module generates hidden states and saves them to disk for offline training.

Usage::

    speculators generate-offline-data \
        --model meta-llama/Llama-3.1-8B-Instruct \
        --preprocessed-data sharegpt \
        --output ./training_data \
        --max-samples 5000
"""

import asyncio
import logging
import sys
from functools import partial
from types import SimpleNamespace

import typer
from datasets import load_from_disk

from speculators.data_generation import offline_runner as _offline_runner
from speculators.data_generation.offline_args import parse_args, validate_options
from speculators.data_generation.vllm_client import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_REQUEST_TIMEOUT,
)
from speculators.train.logger import setup_root_logger

logger = logging.getLogger(__name__)

# Preserve the historical helper imports while sharing their implementation.
_FailureTracker = _offline_runner.FailureTracker
_validate_and_publish = _offline_runner.validate_and_publish
_worker = partial(_offline_runner.worker, log=logger)
_feed_queue = _offline_runner.feed_queue
_shutdown_workers = partial(_offline_runner.shutdown_workers, log=logger)


def generate_offline_data_command(ctx: typer.Context) -> None:
    """Generate hidden states offline from a vLLM server."""
    args = parse_args(ctx.args, prog=ctx.command_path)
    _run(args)


def generate_offline_data(
    model: str | None = None,
    endpoint: str = "http://localhost:8000/v1",
    preprocessed_data: str = "./output",
    max_samples: int | None = None,
    output: str | None = None,
    concurrency: int = 32,
    validate_outputs: bool = False,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    fail_on_error: bool = False,
    max_consecutive_errors: int | None = None,
    world_size: int = 1,
    rank: int = 0,
    speczip_codec: str | None = None,
) -> None:
    """Preserve the direct Python API while both CLIs use the shared parser."""
    args = SimpleNamespace(
        model=model,
        endpoint=endpoint,
        preprocessed_data=preprocessed_data,
        output=output,
        max_samples=max_samples,
        concurrency=concurrency,
        validate_outputs=validate_outputs,
        request_timeout=request_timeout,
        max_retries=max_retries,
        fail_on_error=fail_on_error,
        max_consecutive_errors=max_consecutive_errors,
        world_size=world_size,
        rank=rank,
        speczip_codec=speczip_codec,
    )
    validate_options(args)
    _run(args)


def _run(args) -> None:
    setup_root_logger()
    logger.info("Offline HS generation using %s", _offline_runner.__file__)
    try:
        dataset = load_from_disk(args.preprocessed_data)
        asyncio.run(_offline_runner.run_generation(args, dataset, log=logger))
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception:
        logger.exception("Data generation failed")
        sys.exit(1)
    logger.info("Data generation complete!")
