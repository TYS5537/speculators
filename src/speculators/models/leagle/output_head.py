"""Runtime-only sharing and forward-local autocast copies of output matrices."""

import torch
from torch.distributed.tensor import DTensor
from torch.nn import functional


def project_output(hidden, weight, down_weight=None):
    """Project the trained dense or factorized head with native autograd."""
    if down_weight is not None:
        hidden = functional.linear(hidden, down_weight)
    return functional.linear(hidden, weight)


def cast_frozen_weight(weight):
    """Cast a frozen projection once for reuse across its loss chunks."""
    device_type = weight.device.type
    if (
        weight.dtype == torch.float32
        and not weight.requires_grad
        and torch.is_autocast_enabled(device_type)
        and torch.get_autocast_dtype(device_type) in (torch.bfloat16, torch.float16)
    ):
        return weight.to(dtype=torch.get_autocast_dtype(device_type))
    return weight


def training_output_weights(model, *, cache_autocast=False, step=0):
    """Reuse frozen FP32 weight casts for one chunked forward/backward graph.

    Autocast does not cache frozen parameters. Repeated chunk projections would
    otherwise cast the entire vocabulary matrix every time, including checkpoint
    replay. Never change model parameters or cache across optimizer steps. Shared
    heads reuse one copy; already low-precision and trainable weights stay intact.
    """
    draft = (
        model.head_for_step(step).up_proj.weight
        if getattr(model, "low_rank_main", False)
        else model.lm_head.weight
    )
    teacher = model.verifier_lm_head.weight
    if not cache_autocast:
        return draft, teacher
    output = cast_frozen_weight(draft)
    return output, output if teacher is draft else cast_frozen_weight(teacher)


def share_output_head(model):
    draft, teacher = model.lm_head.weight, model.verifier_lm_head.weight
    if draft.requires_grad or teacher.requires_grad:
        raise ValueError("Output-head sharing requires both weights to be frozen")
    if (
        draft.is_meta
        or teacher.is_meta
        or draft.shape != teacher.shape
        or draft.dtype != teacher.dtype
        or draft.device != teacher.device
    ):
        raise ValueError("Output-head sharing requires loaded, matching matrices")
    if not torch.equal(draft, teacher) or not torch.isfinite(draft).all():
        raise ValueError(
            "Output-head sharing requires exactly identical finite weights"
        )
    if draft is teacher:
        return teacher.detach().clone()
    reference = teacher.detach()
    if draft.untyped_storage().data_ptr() == teacher.untyped_storage().data_ptr():
        reference = reference.clone()
    model.verifier_lm_head.weight = draft
    # Hold the old teacher only until setup/resume validation finishes. It is not
    # registered on the model, put into the optimizer, or saved in a checkpoint.
    return reference


@torch.no_grad()
def validate_shared_output_head(model, reference):
    draft, teacher = model.lm_head.weight, model.verifier_lm_head.weight
    if draft is not teacher or draft.requires_grad or teacher.requires_grad:
        raise ValueError("Shared output-head identity or frozen state was lost")
    actual = draft.full_tensor() if isinstance(draft, DTensor) else draft
    if not torch.equal(
        actual.to(device=reference.device, dtype=reference.dtype), reference
    ):
        raise ValueError(
            "Checkpoint output head differs from the frozen teacher; "
            "disable output-head sharing"
        )
