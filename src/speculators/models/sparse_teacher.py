"""Ragged, full-vocabulary-normalized teacher distributions for training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch.utils.checkpoint import checkpoint

_NORMALIZER_ROWS = 128


def _log_partition(logits):
    return logits.float().logsumexp(dim=-1)


def _normalizers(logits):
    # Avoid retaining a second [anchors * block_size, vocab] FP32 matrix
    # through backward. Recompute one row chunk at a time for large batches.
    if len(logits) <= _NORMALIZER_ROWS:
        return _log_partition(logits)
    replay = logits.requires_grad and torch.is_grad_enabled()
    return torch.cat(
        [
            checkpoint(
                _log_partition, chunk, use_reentrant=False, preserve_rng_state=False
            )
            if replay
            else _log_partition(chunk)
            for chunk in logits.split(_NORMALIZER_ROWS)
        ]
    )


class SparseTerms(NamedTuple):
    ce: torch.Tensor
    overlap: torch.Tensor
    ids: torch.Tensor


@dataclass(frozen=True)
class SparseTeacher:
    """One packed sequence in CSR format, with a residual category per token.

    The codec verifies each row before collation. In particular, the first
    entry is the teacher's argmax and every row contains at least one entry.
    """

    offsets: torch.Tensor
    ids: torch.Tensor
    probs: torch.Tensor
    tail: torch.Tensor
    vocab_size: int

    @classmethod
    def from_cache(cls, sample: dict) -> SparseTeacher:
        return cls(
            sample["speczip_teacher_offsets"],
            sample["speczip_teacher_ids"],
            sample["speczip_teacher_probs"],
            sample["speczip_teacher_tail"],
            int(sample["speczip_teacher_vocab_size"]),
        )

    def _map(self, function):
        return SparseTeacher(
            function(self.offsets),
            function(self.ids),
            function(self.probs),
            function(self.tail),
            self.vocab_size,
        )

    def to(self, device, *, non_blocking=False):
        return self._map(lambda t: t.to(device, non_blocking=non_blocking))

    def pin_memory(self):
        return self._map(lambda t: t.pin_memory())

    def narrow(self, start: int, length: int) -> SparseTeacher:
        """Cheap contiguous CPU slice for dataset prefixes and LEAGLE shifts."""
        if not length:
            start = 0
        if start < 0 or length < 0 or start + length > len(self.tail):
            raise ValueError("Top-K teacher prefix does not match the token sequence")
        offsets = self.offsets[start : start + length + 1]
        entries = slice(int(offsets[0]), int(offsets[-1]))
        return SparseTeacher(
            offsets - offsets[0],
            self.ids[entries],
            self.probs[entries],
            self.tail[start : start + length],
            self.vocab_size,
        )

    @classmethod
    def pack(cls, items: list[SparseTeacher], length: int) -> SparseTeacher:
        """Truncate at the pack boundary and pad with masked one-hot rows."""
        vocab = items[0].vocab_size
        offsets = [torch.zeros(1, dtype=torch.long)]
        ids, probs, tails = [], [], []
        used = 0
        for item in items:
            if not isinstance(item, cls) or item.vocab_size != vocab:
                raise ValueError("Cannot mix teacher formats or vocabularies")
            n = min(length, len(item.tail))
            row = item.narrow(0, n)
            offsets.append(row.offsets[1:] + used)
            ids.append(row.ids)
            probs.append(row.probs)
            tails.append(row.tail)
            used += len(row.ids)
            length -= n
            if not length:
                break
        if length:
            offsets.append(torch.arange(1, length + 1) + used)
            ids.append(torch.zeros(length, dtype=torch.int32))
            probs.append(torch.ones(length, dtype=torch.float32))
            tails.append(torch.zeros(length, dtype=torch.float32))
        return cls(
            torch.cat(offsets),
            torch.cat(ids),
            torch.cat(probs),
            torch.cat(tails),
            vocab,
        )

    def select(self, rows: torch.Tensor | slice) -> SparseTeacher:
        """Gather arbitrary teacher positions, including repeated block anchors."""
        if isinstance(rows, slice):
            rows = torch.arange(len(self.tail), device=self.tail.device)[rows]
        starts = self.offsets[rows]
        counts = self.offsets[rows + 1] - starts
        offsets = torch.nn.functional.pad(counts.cumsum(0), (1, 0))
        shifts = torch.repeat_interleave(starts - offsets[:-1], counts)
        indices = torch.arange(shifts.numel(), device=shifts.device) + shifts
        return SparseTeacher(
            offsets,
            self.ids[indices],
            self.probs[indices],
            self.tail[rows],
            self.vocab_size,
        )

    @property
    def target_ids(self) -> torch.Tensor:
        return self.ids[self.offsets[:-1]].long().unsqueeze(0)

    def evaluate(self, logits: torch.Tensor, loss_config) -> SparseTerms:
        """Evaluate hard-label CE and shared-support TV without dense targets."""
        if not loss_config or not set(loss_config) <= {"ce", "tv"}:
            raise ValueError("Top-K teachers support only CE and TV losses")
        if logits.shape[-1] != self.vocab_size or logits.numel() != (
            len(self.tail) * self.vocab_size
        ):
            raise ValueError(
                "Top-K teacher requires aligned rows and the full vocabulary"
            )
        shape = logits.shape[:-1]
        rows = torch.arange(len(self.tail), device=logits.device)
        owners = torch.repeat_interleave(
            rows, self.offsets.diff(), output_size=self.ids.numel()
        )
        scores = logits.reshape(-1, self.vocab_size)
        log_z = _normalizers(scores)
        log_q = scores[owners, self.ids.long()].float() - log_z[owners]
        ids = self.target_ids.reshape(-1)
        ce = -log_q[self.offsets[:-1]]
        q = log_q.exp()
        # The omitted draft mass must remain differentiable. Re-normalizing the
        # retained tokens alone would change both the objective and its gradient.
        q_tail = (1 - torch.zeros_like(self.tail).scatter_add(0, owners, q)).clamp_min(
            0
        )
        overlap = torch.minimum(self.tail, q_tail).scatter_add(
            0, owners, torch.minimum(self.probs, q)
        )
        return SparseTerms(
            ce.view(shape), overlap.clamp_max(1).view(shape), ids.view(shape)
        )


def select_teacher(teacher, rows):
    if isinstance(teacher, SparseTeacher):
        return teacher.select(rows)
    return teacher[:, rows]
