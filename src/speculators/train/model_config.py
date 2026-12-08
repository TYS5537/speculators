"""Training model-configuration compatibility and checkpoint override policy."""

import argparse
import logging

from transformers import PretrainedConfig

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

PRETRAINED_RUNTIME_CONFIG_FIELDS = {"confidence_detach_features"}


# Model fields, their CLI destinations and historical checkpoint defaults.


def plan_pretrained_config_overrides(
    args: argparse.Namespace,
    config: PretrainedConfig,
    provided: set[str],
) -> tuple[dict[str, object], dict[str, object]]:
    """Collect inherited arguments and allowed overrides without mutating either."""
    incompatible: list[str] = []
    inherited_args: dict[str, object] = {}
    runtime_overrides: dict[str, object] = {}

    if config.speculators_model_type != "dspark":
        raise ValueError("This branch trains DSpark checkpoints only")
    for dest, flag in PRETRAINED_MODEL_CONFIG_FLAGS.items():
        field = dest
        if not hasattr(config, field) or not hasattr(args, dest):
            continue
        checkpoint_value = getattr(config, field)
        cli_value = getattr(args, dest)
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

    for dest, value in inherited_args.items():
        setattr(args, dest, value)
    for dest, value in runtime_overrides.items():
        setattr(config, dest, value)
    if runtime_overrides:
        changes = []
        for field, value in runtime_overrides.items():
            dest = field
            changes.append(f"{PRETRAINED_MODEL_CONFIG_FLAGS[dest]}={value!r}")
        logger.info(
            "Applied explicit overrides to pretrained config: %s",
            ", ".join(changes),
        )


def draft_init_conflict(
    _speculator_type: str,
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
    reason = draft_init_conflict(
        args.speculator_type, args.from_pretrained, args.draft_config, provided
    )
    if reason:
        parser.error(reason)
