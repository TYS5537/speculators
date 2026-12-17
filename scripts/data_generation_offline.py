#!/usr/bin/env python3
"""
Generate hidden states for offline DSpark and LEAGLE training.

Usage:
    python scripts/data_generation_offline.py \
        --model ../../Qwen3-4B --endpoint http://127.0.0.1:8003/v1 \
        --preprocessed-data ../../datasets/open_perfectblend_qwen3_4b_700k \
        --output ./training_data \
        --max-samples 5000
"""

import asyncio
import logging
import sys
from functools import partial

from datasets import load_from_disk

from speculators.data_generation import offline_runner as _offline_runner
from speculators.data_generation.offline_args import parse_args
from speculators.train.logger import setup_root_logger

logger = logging.getLogger(__name__)

# Preserve the historical helper imports while sharing their implementation.
_FailureTracker = _offline_runner.FailureTracker
_publish_hidden_states = _offline_runner.publish_hidden_states
worker = partial(_offline_runner.worker, legacy=True, log=logger)
_feed_queue = partial(_offline_runner.feed_queue, legacy=True)
_shutdown_workers = partial(_offline_runner.shutdown_workers, log=logger)


async def generate_and_save_hidden_states(args, dataset):
    return await _offline_runner.run_generation(args, dataset, legacy=True, log=logger)


def main():
    args = parse_args()
    setup_root_logger()

    logger.info("Generating offline hidden states for DSpark and LEAGLE")

    dataset = load_from_disk(args.preprocessed_data)

    try:
        asyncio.run(generate_and_save_hidden_states(args, dataset))
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception:
        logger.exception("Data generation failed")
        sys.exit(1)

    logger.info("Data generation complete!")


if __name__ == "__main__":
    main()
