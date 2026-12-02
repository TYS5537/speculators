"""Training model-configuration compatibility and checkpoint override policy."""

import argparse
import json
import logging
import math
from pathlib import Path

from transformers import PretrainedConfig

from speculators.models.mmuse.config import MMUSE_OPTION_FIELDS, validate_mmuse_options

DEFAULT_FEEDBACK_RANK = 256


def _validate_feedback_options(speculator_type, draft, loss):
    if draft.leagle_feedback_rank < 1 or loss.leagle_feedback_top_k < 1:
        raise ValueError("LEAGLE feedback rank and top-k must be positive")
    if not math.isfinite(loss.leagle_feedback_loss_weight) or (
        loss.leagle_feedback_loss_weight < 0
    ):
        raise ValueError("LEAGLE feedback loss weight must be finite and nonnegative")
    if (
        speculator_type != "leagle"
        and not draft.from_pretrained
        and (
            draft.leagle_feedback_rank != DEFAULT_FEEDBACK_RANK
            or loss.leagle_feedback_top_k != 1
            or loss.leagle_feedback_loss_weight != 1
        )
    ):
        raise ValueError("Latent feedback settings require a LEAGLE model")
    if draft.leagle_latent_feedback != "identity":
        provided = getattr(draft, "model_fields_set", None)
        if provided is None:
            provided = getattr(draft, "_provided_model_config_dests", ())
        if "leagle_latent_rollout" in provided and not draft.leagle_latent_rollout:
            raise ValueError(
                "Latent feedback conflicts with --no-leagle-latent-rollout"
            )
        draft.leagle_latent_rollout = True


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
    _validate_feedback_options(speculator_type, draft, loss)
    if draft.loop_mode != "full" and speculator_type != "leagle":
        raise ValueError("--loop-mode is only supported by --speculator-type leagle")
    if (
        draft.leagle_latent_rollout
        and speculator_type != "leagle"
        and not draft.from_pretrained
    ):
        raise ValueError("--leagle-latent-rollout requires a LEAGLE model")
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
    "leagle_latent_rollout": "--leagle-latent-rollout",
    "leagle_latent_feedback": "--leagle-latent-feedback",
    "leagle_feedback_rank": "--leagle-feedback-rank",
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
    "dflash_context_residual": "--dflash-context-residual",
    "dflash_block_position_embedding": "--dflash-block-position-embedding",
    "dflash_gated_layer_fusion": "--dflash-gated-layer-fusion",
    "dflash2_dynamic_conv": "--dflash2-dynamic-conv",
    "dflash2_conv_kernel_size": "--dflash2-conv-kernel-size",
    "dflash2_conv_group_size": "--dflash2-conv-group-size",
    "dflash2_candidate_selector": "--dflash2-candidate-selector",
    "dflash2_selector_rank": "--dflash2-selector-rank",
    "dflash2_selector_top_k": "--dflash2-selector-top-k",
    "dflash2_selector_search_mode": (
        "--dflash2-selector-greedy/--dflash2-selector-global"
    ),
    "dflash2_selector_loss_weight": "--dflash2-selector-loss-weight",
    "conv_kernel_size": "--conv-kernel-size",
    "conv_group_size": "--conv-group-size",
    "selector_rank": "--selector-rank",
    "selector_top_k": "--selector-top-k",
    "markov_rank": "--markov-rank",
    "markov_head_type": "--markov-head-type",
    "enable_correction_head": "--enable-correction-head",
    "correction_output_mode": "--correction-output-mode",
    "correction_hidden_size": "--correction-hidden-size",
    "correction_rank": "--correction-rank",
    "correction_lm_head_fusion": "--correction-lm-head-fusion",
    "correction_num_layers": "--correction-num-layers",
    "correction_num_heads": "--correction-num-heads",
    "correction_gate_bias": "--correction-gate-bias",
    "correction_hidden_aux_loss": "--correction-hidden-aux-loss",
    "correction_hidden_aux_weight": "--correction-hidden-aux-weight",
    "correction_logit_feedback": "--correction-logit-feedback",
    "correction_hidden_feedback": "--correction-hidden-feedback",
    "selector_correction_feedback": "--selector-correction-feedback",
    "correction_project_corrected_hidden": ("--correction-project-corrected-hidden"),
    "correction_with_markov": "--correction-with-markov",
    "correction_markov_gate_bias": "--correction-markov-gate-bias",
    "correction_rollout_metrics": "--correction-rollout-metrics",
    "correction_base_diagnostics": "--correction-base-diagnostics",
    "enable_confidence_head": "--enable-confidence-head",
    "confidence_head_with_markov": "--confidence-head-with-markov",
    "confidence_detach_features": "--confidence-detach-features",
}

PRETRAINED_RUNTIME_CONFIG_FIELDS = {
    "candidate_head_top_k",
    "candidate_head_loss_weight",
    "candidate_head_chunk_size",
    "correction_lm_head_fusion",
    "correction_hidden_aux_weight",
    "correction_rollout_metrics",
    "correction_base_diagnostics",
    "confidence_detach_features",
    "dflash2_selector_loss_weight",
    "dflash2_selector_search_mode",
}

MMUSE_MODEL_CONFIG_FIELDS = MMUSE_OPTION_FIELDS

# Model fields, their CLI destinations and historical checkpoint defaults.
RESUME_ROLLOUT_FIELDS = {
    "leagle": {
        "latent_rollout": ("leagle_latent_rollout", False),
        "latent_feedback": ("leagle_latent_feedback", "identity"),
        "feedback_rank": ("leagle_feedback_rank", DEFAULT_FEEDBACK_RANK),
    },
    "mmuse": {"correction_logit_feedback": ("correction_logit_feedback", True)},
}


def resolve_resume_rollout(checkpoint: Path, algorithm: str, requested: dict) -> dict:
    """Reconcile rollout conditioning with the checkpoint selected for auto-resume."""
    path = checkpoint / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    resolved = {}
    for field, (dest, default) in RESUME_ROLLOUT_FIELDS[algorithm].items():
        saved = config.get(field, default)
        if (
            type(saved) is not type(default)
            or (
                field == "latent_feedback"
                and saved not in {"identity", "state_projection", "distilled"}
            )
            or (field == "feedback_rank" and saved < 1)
        ):
            raise ValueError(f"Invalid {field} in {path}: {saved!r}")
        if dest in requested and requested[dest] != saved:
            raise ValueError(
                f"Cannot resume {checkpoint} with {field}={requested[dest]}: "
                f"the checkpoint uses {saved}. Use the saved setting or a fresh path."
            )
        resolved[dest] = saved
    return resolved


def leagle_feedback_conversion(args, config, provided=None):
    """Plan an explicit upgrade without replacing a learned feedback module."""
    if provided is None:
        provided = getattr(args, "_provided_model_config_dests", set())
    if (
        getattr(config, "speculators_model_type", None) == "leagle"
        and "leagle_latent_feedback" in provided
        and (
            getattr(config, "latent_feedback", "identity"),
            args.leagle_latent_feedback,
        )
        in {
            ("identity", "state_projection"),
            ("identity", "distilled"),
            ("state_projection", "distilled"),
        }
    ):
        if "leagle_latent_rollout" in provided and not args.leagle_latent_rollout:
            raise ValueError(
                "Latent feedback conflicts with --no-leagle-latent-rollout"
            )
        rank = (
            args.leagle_feedback_rank
            if "leagle_feedback_rank" in provided
            else getattr(config, "feedback_rank", DEFAULT_FEEDBACK_RANK)
        )
        return args.leagle_latent_feedback, rank
    return None


def plan_pretrained_config_overrides(
    args: argparse.Namespace,
    config: PretrainedConfig,
    provided: set[str],
) -> tuple[dict[str, object], dict[str, object]]:
    """Collect inherited arguments and allowed overrides without mutating either."""
    incompatible: list[str] = []
    inherited_args: dict[str, object] = {}
    runtime_overrides: dict[str, object] = {}

    if (
        getattr(args, "leagle_latent_rollout", False)
        and config.speculators_model_type != "leagle"
    ):
        raise ValueError("--leagle-latent-rollout requires a LEAGLE checkpoint")
    conversion = leagle_feedback_conversion(args, config, provided)
    feedback_fields = RESUME_ROLLOUT_FIELDS["leagle"]
    if conversion:
        mode, rank = conversion
        runtime_overrides.update(
            latent_rollout=True, latent_feedback=mode, feedback_rank=rank
        )
    for dest, flag in PRETRAINED_MODEL_CONFIG_FLAGS.items():
        field = dest.removeprefix("leagle_") if dest.startswith("leagle_") else dest
        if not hasattr(config, field) or not hasattr(args, dest):
            continue
        if conversion and field in feedback_fields:
            inherited_args[dest] = runtime_overrides[field]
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
    mmuse_overrides = provided & MMUSE_MODEL_CONFIG_FIELDS
    if mmuse_overrides and getattr(config, "speculators_model_type", None) != "mmuse":
        raise ValueError(
            "Correction, backbone enhancement and Selector options require a "
            "MMuse checkpoint; --from-pretrained cannot add them to a baseline "
            "checkpoint. Start a fresh model with --speculator-type mmuse."
        )

    inherited_args, runtime_overrides = plan_pretrained_config_overrides(
        args, config, provided
    )

    # Validate the final saved-config/CLI combination before mutating either
    # object. Parser defaults are not checkpoint values, and an invalid runtime
    # override must not leave an otherwise reusable config partially changed.
    if getattr(config, "speculators_model_type", None) == "mmuse":
        candidate = {
            field: getattr(config, field)
            for field in PRETRAINED_MODEL_CONFIG_FLAGS
            if hasattr(config, field)
        }
        validate_mmuse_options({**candidate, **runtime_overrides})
    if getattr(config, "speculators_model_type", None) == "leagle":
        type(config).from_dict({**config.to_dict(), **runtime_overrides})

    for dest, value in inherited_args.items():
        setattr(args, dest, value)
    for dest, value in runtime_overrides.items():
        setattr(config, dest, value)
    if runtime_overrides:
        changes = []
        for field, value in runtime_overrides.items():
            dest = RESUME_ROLLOUT_FIELDS["leagle"].get(field, (field, None))[0]
            changes.append(f"{PRETRAINED_MODEL_CONFIG_FLAGS[dest]}={value!r}")
        logger.info(
            "Applied explicit overrides to pretrained config: %s",
            ", ".join(changes),
        )


def draft_init_conflict(
    speculator_type: str,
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
    elif speculator_type == "mtp":
        reason = (
            "--speculator-type mtp reuses the verifier's decoder config, so these "
            "options do not apply"
        )
    elif draft_config:
        reason = (
            "--draft-config defines the draft decoder, so these flags conflict with it"
        )
    else:
        return None

    if draft_config and (from_pretrained or speculator_type == "mtp"):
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
