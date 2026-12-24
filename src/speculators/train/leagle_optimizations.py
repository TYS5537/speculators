"""Two optional master switches for LEAGLE training execution optimizations.

Masters take precedence over individual settings, including saved run settings.
None preserves the existing individual controls. The safe group means no extra
gradient differences were observed against its prerequisite path in CPU tests;
it is not a guarantee of bitwise equivalence on every accelerator.
"""

from collections.abc import Mapping

GROUP_DEFAULTS = {
    "leagle_safe_optimizations": None,
    "leagle_numerical_optimizations": None,
}

SAFE_OPTIONS = (
    "leagle_teacher_cache",
    "leagle_teacher_cache_supervised",
    "leagle_cache_frozen_head_weights",
    "leagle_cache_teacher_indices",
    "leagle_selective_checkpoint",
    "leagle_cache_attention_masks",
    "leagle_fsdp_keep_forward_params",
    "leagle_share_output_head",
    "leagle_ddp_gradient_as_bucket_view",
)
NUMERICAL_OPTIONS = (
    "leagle_reuse_training_kv",
    "leagle_chunked_loss",
    "leagle_sparse_attention",
    "leagle_candidate_grad_addmm",
    "leagle_masked_head",
    "leagle_shared_loss_normalization",
    "leagle_stream_main_loss",
    "leagle_align_candidate_chunks",
    "leagle_ddp_batched_grad_copy",
)
_CANDIDATE_OPTIONS = (
    "leagle_candidate_grad_addmm",
    "leagle_align_candidate_chunks",
)
_DISABLED_FOR_LOW_RANK_MAIN = (
    *_CANDIDATE_OPTIONS,
    "leagle_candidate_backward_recompute",
    "leagle_stream_main_loss",
)
_CHUNKED_OPTIONS = (
    "leagle_chunked_loss",
    "leagle_masked_head",
    "leagle_shared_loss_normalization",
    "leagle_stream_main_loss",
    "leagle_align_candidate_chunks",
    "leagle_teacher_cache",
)


def validate_optimization_options(
    options, speculator_type: str, draft_attn_impl: str
) -> None:
    """Check optimization eligibility, resource sizes, and backend requirements."""
    flags = (*SAFE_OPTIONS, *NUMERICAL_OPTIONS, "leagle_candidate_backward_recompute")
    enabled = options.leagle_ddp_bucket_cap_mb is not None or any(
        getattr(options, flag) for flag in flags
    )
    if enabled and speculator_type != "leagle":
        raise ValueError(
            "LEAGLE training optimizations require --speculator-type leagle"
        )
    if (
        min(
            options.leagle_loss_chunk_size,
            options.leagle_attn_chunk_size,
            options.leagle_teacher_cache_mb,
            options.leagle_attention_mask_cache_mb,
        )
        < 1
    ):
        raise ValueError(
            "LEAGLE optimization chunk sizes and cache budget must be positive"
        )
    if options.leagle_sparse_attention and draft_attn_impl != "sdpa":
        raise ValueError("LEAGLE sparse attention requires --draft-attn-impl sdpa")
    if options.leagle_teacher_cache_supervised and not options.leagle_teacher_cache:
        raise ValueError("Supervised teacher cache requires --leagle-teacher-cache")
    if options.leagle_fsdp_keep_forward_params and not options.fsdp_shard:
        raise ValueError("LEAGLE parameter retention requires --fsdp-shard")


def validate_cache_dependencies(options) -> None:
    """Validate teacher indexing, attention mask caching and checkpointing."""
    if options.leagle_cache_teacher_indices and not options.leagle_teacher_cache:
        raise ValueError("Teacher index plans require --leagle-teacher-cache")
    if (
        options.leagle_selective_checkpoint or options.leagle_cache_attention_masks
    ) and not options.leagle_sparse_attention:
        raise ValueError("Selective checkpoint and mask cache require sparse attention")
    if options.leagle_selective_checkpoint and not options.activation_checkpointing:
        raise ValueError("Selective checkpoint requires activation checkpointing")


def _candidate_only_options(options):
    if not options.get("candidate_head_only", False):
        return {}
    # Second-stage KL always chunks its own vocabulary projection. There is no
    # target/main loss or decoder backward to cache, combine, or checkpoint.
    return dict.fromkeys(
        (
            *_CHUNKED_OPTIONS,
            "leagle_teacher_cache_supervised",
            "leagle_cache_frozen_head_weights",
            "leagle_cache_teacher_indices",
            "leagle_selective_checkpoint",
            "leagle_fsdp_keep_forward_params",
        ),
        False,
    )


def resolve_optimization_groups(options: Mapping[str, object]) -> dict[str, object]:
    """Return effective member settings without changing model/training recipes.

    Safe optimizations never introduce numerical prerequisites themselves. Turning
    off the numerical group also disables implicit chunking/sparse prerequisites,
    and selects native candidate backward recomputation when a candidate head exists.
    Calling again after checkpoint architecture resolution is intentional/idempotent.
    """
    safe, numerical = (options.get(name) for name in GROUP_DEFAULTS)
    low_rank_main = bool(options.get("candidate_head", False)) and not options.get(
        "candidate_rerank", True
    )
    if safe is None and numerical is None and not low_rank_main:
        return _candidate_only_options(options)
    if any(
        value is not None and not isinstance(value, bool) for value in (safe, numerical)
    ):
        raise ValueError("LEAGLE optimization groups must be boolean or unset")
    if options.get("speculator_type", "leagle") != "leagle":
        raise ValueError("LEAGLE optimization groups require --speculator-type leagle")

    updates = {}
    candidate = (
        bool(options.get("candidate_head", False))
        or bool(options.get("candidate_head_only", False))
    ) and not low_rank_main
    ddp = not bool(options.get("fsdp_shard", False))
    if numerical is not None:
        updates.update(dict.fromkeys(NUMERICAL_OPTIONS, numerical))
        for name in _CANDIDATE_OPTIONS:
            updates[name] = numerical and candidate
        updates["leagle_candidate_backward_recompute"] = candidate and not numerical
        updates["leagle_ddp_batched_grad_copy"] = numerical and ddp
        if not numerical:
            updates["leagle_ddp_bucket_cap_mb"] = None
    if low_rank_main:
        # The main head uses ordinary autograd for both trainable factors.
        # With no numerical group keep already-disabled defaults out of run.yaml.
        updates.update(
            {
                key: False
                for key in _DISABLED_FOR_LOW_RANK_MAIN
                if numerical is not None or options.get(key)
            }
        )

    effective = {**options, **updates}
    chunked = numerical is not False and any(
        effective.get(name, False) for name in _CHUNKED_OPTIONS
    )
    sparse = bool(effective.get("leagle_sparse_attention", False))
    if safe is not None:
        updates.update(
            leagle_teacher_cache=safe and chunked,
            leagle_teacher_cache_supervised=safe and chunked,
            leagle_cache_frozen_head_weights=safe and chunked,
            leagle_cache_teacher_indices=safe and chunked,
            leagle_selective_checkpoint=(
                safe and sparse and bool(options.get("activation_checkpointing", False))
            ),
            leagle_cache_attention_masks=safe and sparse,
            leagle_fsdp_keep_forward_params=(
                safe and bool(options.get("fsdp_shard", False))
            ),
            leagle_share_output_head=safe,
            leagle_ddp_gradient_as_bucket_view=safe and ddp,
        )
    if numerical is False:
        # Teacher caching implicitly enables chunking in model.forward. The safe
        # master must not bring that numerical path back through a dependency.
        updates.update(
            leagle_teacher_cache=False,
            leagle_teacher_cache_supervised=False,
            leagle_cache_frozen_head_weights=False,
            leagle_cache_teacher_indices=False,
            leagle_selective_checkpoint=False,
            leagle_cache_attention_masks=False,
        )
    return {**updates, **_candidate_only_options(options)}


def apply_runtime_optimization_groups(config, args, model):
    """Resolve checkpoint capabilities and record the effective runtime settings."""
    architecture_updated = False
    if model.config.speculators_model_type == "leagle":
        # Inherit the loaded output architecture before resolving runtime groups,
        # even when neither master was explicitly supplied on the command line.
        names = ["candidate_head", "candidate_rerank"]
        if getattr(args, "from_pretrained", None):
            # The model loader reconciles argparse values, but run.yaml comes
            # from the typed config. Preserve recurrence there too, otherwise
            # a resumed head-only run could request the parser's full/1 defaults.
            names += ["num_loops", "loop_mode"]
        if getattr(model.config, "candidate_head", False):
            names += [
                "candidate_head_rank",
                "candidate_head_top_k",
                "candidate_head_loss_weight",
                "candidate_head_chunk_size",
            ]
        for name in names:
            value = getattr(model.config, name, getattr(config.draft, name))
            architecture_updated |= getattr(config.draft, name) != value
            setattr(args, name, value)
            setattr(config.draft, name, value)
            config._provenance[name] = "checkpoint"  # noqa: SLF001
    candidate = bool(getattr(model.config, "candidate_head", False))
    updates = resolve_optimization_groups(
        {
            **vars(args),
            "speculator_type": model.config.speculators_model_type,
            "candidate_head": candidate,
        }
    )
    for name, value in updates.items():
        architecture_updated |= getattr(config.trainer, name) != value
        setattr(args, name, value)
        setattr(config.trainer, name, value)
        config._provenance[name] = "group"  # noqa: SLF001 -- resolved run manifest.
    return architecture_updated
