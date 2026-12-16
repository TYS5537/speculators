"""Training model-configuration compatibility and checkpoint override policy."""

import argparse
import json
import logging
import math
from pathlib import Path

from transformers import PretrainedConfig


def validate_leagle_block_size(
    width: int, steps: int | None, *, saved: int | None = None, upgrade: bool = False
) -> None:
    if width < 1 or (steps is not None and width > steps):
        raise ValueError("--leagle-block-size must be between 1 and --ttt-steps")
    if saved is not None and width != saved and not (upgrade and saved == 1):
        raise ValueError(
            f"--leagle-block-size={width} conflicts with checkpoint width {saved}. "
            "Only a fresh backbone run from a token AR checkpoint can change "
            "the block size. Use --no-resume-from-checkpoint and a new --save-path."
        )


def validate_leagle_training_options(
    speculator_type: str,
    draft,
    loss,
    *,
    candidate_type_error: str = (
        "--candidate-head / --no-candidate-rerank are only supported "
        "by --speculator-type leagle"
    ),
) -> None:
    """Check loop supervision and candidate training in both CLI representations."""
    if draft.leagle_block_size != 1 and speculator_type != "leagle":
        raise ValueError("--leagle-block-size requires --speculator-type leagle")
    # A pretrained draft may supply a longer horizon after config loading.
    if speculator_type == "leagle":
        validate_leagle_block_size(
            draft.leagle_block_size, None if draft.from_pretrained else loss.ttt_steps
        )
    if draft.loop_mode != "full" and speculator_type != "leagle":
        raise ValueError("--loop-mode is only supported by --speculator-type leagle")
    if not math.isfinite(loss.leagle_loop_hs_loss_weight) or (
        loss.leagle_loop_hs_loss_weight < 0
    ):
        raise ValueError("--leagle-loop-hs-loss-weight must be finite and nonnegative")
    if loss.leagle_loop_hs_loss and (
        speculator_type != "leagle" or draft.candidate_head_only
    ):
        raise ValueError(
            "Loop HS alignment requires --speculator-type leagle and backbone "
            "training; --candidate-head-only is unsupported"
        )
    if (
        draft.candidate_head
        or draft.candidate_head_only
        or not draft.candidate_rerank
        or draft.candidate_head_train_stride > 1
    ) and speculator_type != "leagle":
        raise ValueError(candidate_type_error)
    if draft.candidate_head_only and (
        not draft.from_pretrained or not draft.candidate_rerank
    ):
        raise ValueError(
            "--candidate-head-only requires --from-pretrained and candidate reranking"
        )
    if draft.candidate_head_only and any(
        value is not None
        for value in (
            draft.draft_vocab_size,
            draft.d2t_path,
            draft.t2d_path,
            draft.token_freq_path,
        )
    ):
        raise ValueError(
            "Candidate-only training inherits vocabulary mappings; "
            "omit vocabulary overrides"
        )


# CLI flags that synthesize the draft decoder shape. They conflict with both
# --from-pretrained and --draft-config, each of which fully defines the draft.
DECODER_SHAPING_FLAGS: dict[str, str] = {
    "num_layers": "--num-layers",
    "draft_arch": "--draft-arch",
    "draft_hidden_act": "--draft-hidden-act",
    "sliding_window": "--sliding-window",
    "full_attention_indices": "--full-attention-indices",
}

# Model-config options that would otherwise be silently ignored when a complete
# checkpoint is restored via --from-pretrained. Most change parameter shapes or
# learned proposal semantics and therefore must match the checkpoint. The small
# runtime-only subset below can safely change without adding/removing weights.
PRETRAINED_MODEL_CONFIG_FLAGS: dict[str, str] = {
    "num_loops": "--num-loops",
    "loop_mode": "--loop-mode",
    "leagle_block_size": "--leagle-block-size",
    "candidate_head": "--candidate-head",
    "candidate_rerank": "--candidate-rerank",
    "candidate_head_rank": "--candidate-head-rank",
    "candidate_head_top_k": "--candidate-head-top-k",
    "candidate_head_loss_weight": "--candidate-head-loss-weight",
    "candidate_head_chunk_size": "--candidate-head-chunk-size",
    "target_hidden_state_format": "--target-hidden-state-format",
    "block_size": "--block-size",
    "sample_from_anchor": "--sample-from-anchor",
    "sliding_window_non_causal": "--sliding-window-non-causal",
    "markov_rank": "--markov-rank",
    "markov_head_type": "--markov-head-type",
    "enable_confidence_head": "--enable-confidence-head",
    "confidence_head_with_markov": "--confidence-head-with-markov",
    "confidence_detach_features": "--confidence-detach-features",
}

PRETRAINED_RUNTIME_CONFIG_FIELDS = {
    "candidate_head_top_k",
    "candidate_head_loss_weight",
    "candidate_head_chunk_size",
    "confidence_detach_features",
}


def validate_pretrained_destination(source, destination):
    """Keep training outputs separate from the source checkpoint tree."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source.is_dir() and (
        source == destination
        or source in destination.parents
        or destination in source.parents
    ):
        raise ValueError("Checkpoint-based training requires a separate save directory")


def resolve_resume_rollout(
    checkpoint: Path, algorithm: str, requested: int | None
) -> int:
    """Check model identity before non-strict weight loading and resolve block width."""
    from speculators.models.dspark.config import (  # noqa: PLC0415
        validate_dspark_architecture,
    )
    from speculators.models.leagle.config import (  # noqa: PLC0415
        validate_leagle_rollout,
    )

    path = checkpoint / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("speculators_model_type", algorithm) != algorithm:
        raise ValueError(f"Cannot resume {algorithm} training from {path}")
    if algorithm == "dspark":
        validate_dspark_architecture(config)
        return config.get("block_size", 7)
    validate_leagle_rollout(
        config.get("latent_rollout", False),
        config.get("latent_feedback", "identity"),
    )
    field = "leagle_block_size"
    saved = config.get(field, 1)
    if type(saved) is not int or saved < 1:
        raise ValueError(f"Invalid {field} in {path}: {saved!r}")
    if requested is not None and requested != saved:
        raise ValueError(
            f"Cannot resume {checkpoint} with {field}={requested}: "
            f"the checkpoint uses {saved}. Use the saved setting or a fresh save path."
        )
    return saved


def plan_pretrained_config_overrides(
    args: argparse.Namespace,
    config: PretrainedConfig,
    provided: set[str],
) -> tuple[dict[str, object], dict[str, object]]:
    """Collect inherited arguments and allowed overrides without mutating either."""
    incompatible: list[str] = []
    inherited_args: dict[str, object] = {}
    runtime_overrides: dict[str, object] = {}

    for dest, flag in PRETRAINED_MODEL_CONFIG_FLAGS.items():
        if not hasattr(config, dest) or not hasattr(args, dest):
            continue
        checkpoint_value = getattr(config, dest)
        cli_value = getattr(args, dest)
        if dest == "leagle_block_size":
            validate_leagle_block_size(
                cli_value if dest in provided else checkpoint_value,
                getattr(args, "ttt_steps", None),
                saved=checkpoint_value,
                upgrade=getattr(args, "no_resume_from_checkpoint", False)
                and not getattr(args, "candidate_head_only", False),
            )
            if dest in provided:
                # Load the source architecture strictly, then add the block head.
                continue
        if dest not in provided:
            # Trainer kwargs are built from args later. Inherit the saved value so
            # parser defaults cannot silently reset the checkpoint's policy.
            inherited_args[dest] = checkpoint_value
            continue
        if cli_value == checkpoint_value:
            continue
        if dest in PRETRAINED_RUNTIME_CONFIG_FIELDS:
            runtime_overrides[dest] = cli_value
        else:
            incompatible.append(
                f"{flag}={cli_value!r} (checkpoint: {checkpoint_value!r})"
            )

    if incompatible:
        raise ValueError(
            "--from-pretrained cannot change checkpoint architecture or learned "
            f"proposal semantics: {', '.join(incompatible)}. Remove the conflicting "
            "option(s), use matching values, or start a fresh model without "
            "--from-pretrained."
        )
    return inherited_args, runtime_overrides


def reconcile_pretrained_config_args(
    args: argparse.Namespace,
    config: PretrainedConfig,
    *,
    logger: logging.Logger,
) -> None:
    """Validate the complete checkpoint/CLI merge, then commit it to both objects."""
    provided = set(getattr(args, "_provided_model_config_dests", set()))
    inherited_args, runtime_overrides = plan_pretrained_config_overrides(
        args, config, provided
    )

    # Validate the final saved-config/CLI combination before mutating either
    # object. Parser defaults are not checkpoint values, and an invalid runtime
    # override must not leave an otherwise reusable config partially changed.
    if getattr(config, "speculators_model_type", None) == "leagle":
        type(config).from_dict({**config.to_dict(), **runtime_overrides})

    for dest, value in inherited_args.items():
        setattr(args, dest, value)
    for dest, value in runtime_overrides.items():
        setattr(config, dest, value)
    if runtime_overrides:
        logger.info(
            "Applied explicit runtime-only overrides to pretrained config: %s",
            ", ".join(
                f"{PRETRAINED_MODEL_CONFIG_FLAGS[dest]}={value!r}"
                for dest, value in runtime_overrides.items()
            ),
        )


def draft_init_conflict(
    from_pretrained: str | None,
    draft_config: str | None,
    provided: set[str],
) -> str | None:
    """Check explicitly provided shaping flags, even when equal to their defaults."""
    conflicting = [
        flag for dest, flag in DECODER_SHAPING_FLAGS.items() if dest in provided
    ]
    if from_pretrained:
        reason = (
            "--from-pretrained loads a complete draft model and takes precedence "
            "over all other model-definition options, so these conflict with it"
        )
    elif draft_config:
        reason = (
            "--draft-config defines the draft decoder, so these flags conflict with it"
        )
    else:
        return None

    if draft_config and from_pretrained:
        conflicting.append("--draft-config")
    return f"{reason} (remove them): {', '.join(conflicting)}" if conflicting else None


def validate_draft_init_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    provided: set[str],
) -> None:
    """Report draft initialization conflicts through the legacy CLI."""
    reason = draft_init_conflict(args.from_pretrained, args.draft_config, provided)
    if reason:
        parser.error(reason)
