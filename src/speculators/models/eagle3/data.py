import torch

from speculators.models.sparse_teacher import SparseTeacher
from speculators.train.data import BatchType

__all__ = ["shift_batch"]


def shift_batch(batch: BatchType):
    """Pair auxiliary row i with token, target and loss mask at i + 1."""
    ids = batch["input_ids"][1:]
    teacher = batch["verifier_last_hidden_states"]
    return {
        "input_ids": ids,
        "hidden_states": batch["hidden_states"][:-1],
        "verifier_last_hidden_states": (
            teacher.narrow(1, len(ids))
            if isinstance(teacher, SparseTeacher)
            else teacher[1:]
        ),
        "loss_mask": batch["loss_mask"][1:],
        # Empty fallback samples must retain a zero length.
        "lengths": torch.clamp(batch["lengths"] - 1, min=0),
        "position_ids": batch["position_ids"][1:],
    }
