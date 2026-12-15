"""Block-level KV rows retain token-level sliding-window boundaries."""

import pytest
import torch

from speculators.models.leagle.attention import rollout_mask, trajectory_mask
from speculators.models.leagle.sparse_attention import (
    TrajectoryAttention,
    TrajectoryMaskCache,
)


@pytest.mark.parametrize("window", [None, 1, 2, 3, 5, 7])
@pytest.mark.parametrize("step", [0, 1, 2])
def test_block_masks_preserve_prefix_and_lane_isolation(step, window):
    offsets = (0, 3, 5)
    docs = torch.tensor([0, 0, 0, 1, 1, 1, 1, -1])
    positions = torch.tensor([1, 2, 3, 1, 2, 3, 4, 0])
    anchors = torch.tensor([1, 3, 5])
    lanes = len(anchors)
    keys = torch.arange(len(docs) + (step + 1) * lanes)
    packed = trajectory_mask(docs, positions, step, window, anchors, offsets)(
        None, None, torch.arange(lanes)[:, None], keys[None, :]
    )
    for lane, anchor in enumerate(anchors.tolist()):
        # Build the expected keys in actual token positions, including the
        # shifted target row directly before the anchor and one KV per block.
        prefix = torch.arange(positions[anchor])
        draft = positions[anchor] + torch.tensor(offsets[: step + 1])
        distances = draft[-1] - torch.cat((prefix, draft))
        expected = torch.ones_like(distances, dtype=torch.bool)
        if window is not None:
            expected = distances < window
        rollout = rollout_mask(prefix, draft[-1], step, window, offsets[: step + 1])
        torch.testing.assert_close(
            rollout(None, None, None, torch.arange(len(expected))), expected
        )
        row = torch.zeros_like(keys, dtype=torch.bool)
        row[anchor + 1 - len(prefix) : anchor + 1] = expected[: len(prefix)]
        row[len(docs) + lane :: lanes] = expected[len(prefix) :]
        torch.testing.assert_close(packed[lane], row)


def test_chunk_cache_distinguishes_block_schedules():
    docs = torch.zeros(4, dtype=torch.long)
    positions = torch.arange(1, 5)
    cache = TrajectoryMaskCache(1024)
    # Same final position and cache length, different middle key positions.
    for offsets, visible in [
        ((0, 3, 5), [False, True, True]),
        ((0, 1, 5), [False, False, True]),
    ]:
        layout = TrajectoryAttention(
            docs, positions, step=2, window=4, chunk_size=1, block_offsets=offsets
        )
        mask = cache.get(layout, 1, 2)
        torch.testing.assert_close(mask, torch.tensor([[False, False, *visible]]))
        assert cache.get(layout, 1, 2) is mask
