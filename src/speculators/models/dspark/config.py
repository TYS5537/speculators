from typing import Literal

from pydantic import Field, model_validator

from speculators import SpeculatorModelConfig
from speculators.models.dflash.config import DFlashSpeculatorConfig

__all__ = [
    "DSparkSpeculatorConfig",
]


def validate_dspark_architecture(options: dict) -> None:
    """Reject older checkpoints whose DSpark label hides additional modules."""
    extensions = (
        "dflash_context_residual",
        "dflash_block_position_embedding",
        "dflash_gated_layer_fusion",
        "dflash2_dynamic_conv",
        "dflash2_candidate_selector",
        "enable_correction_head",
        "correction_hidden_aux_loss",
        "correction_lm_head_fusion",
        "correction_hidden_feedback",
        "correction_project_corrected_hidden",
        "correction_with_markov",
        "correction_rollout_metrics",
        "correction_base_diagnostics",
    )
    metadata = options.get("speculators_config")
    algorithm = (
        metadata.get("algorithm")
        if isinstance(metadata, dict)
        else getattr(metadata, "algorithm", None)
    )
    if (
        algorithm in {"mmuse", "muse"}
        or any(options.get(key, False) for key in extensions)
        or options.get("selector_correction_feedback", "static") != "static"
        or options.get("correction_output_mode", "hidden") != "hidden"
        or any(
            name in ("MMuseDraftModel", "MuseDraftModel")
            for name in options.get("architectures") or ()
        )
    ):
        raise ValueError(
            "This DSpark checkpoint requires unsupported architecture extensions."
        )


@SpeculatorModelConfig.register("dspark")
class DSparkSpeculatorConfig(DFlashSpeculatorConfig):
    """Baseline DFlash config plus Markov and confidence heads.

    The active sequential head lets each draft position condition on previously
    sampled tokens within the block; the confidence head predicts per-position
    acceptance probability.
    """

    speculators_model_type: Literal["dspark"] = "dspark"
    architectures: list[str] = Field(
        default_factory=lambda: ["DSparkDraftModel"],
        description="Model architectures that can load these weights",
    )

    block_size: int = Field(
        default=7,
        description="DSpark paper proposal length (gamma).",
    )

    sample_from_anchor: bool = Field(
        default=True,
        description=(
            "Whether to sample from the anchor position. "
            "False: anchor is the bonus token, only mask tokens predict "
            "(block_size-1 speculative tokens). "
            "True: sample from anchor and all mask positions "
            "(block_size speculative tokens). "
            "Default True matches DeepSeek/DeepSpec convention."
        ),
    )

    # Sequential (Markov) head.
    markov_rank: int = Field(
        default=256,
        description=(
            "Low-rank dimension of the Markov logit-bias factorization B = W1 @ W2. "
            "Set to 0 to disable the sequential head (pure DFlash drafting)."
        ),
    )
    markov_head_type: Literal["vanilla", "gated", "rnn"] = Field(
        default="vanilla",
        description=(
            "Sequential head variant: 'vanilla' (first-order Markov bias), 'gated' "
            "(hidden-gated bias), or 'rnn' (recurrent state over the block)."
        ),
    )

    markov_init_std: float | None = Field(
        default=None,
        gt=0,
        description="None preserves legacy initialization; upstream recipes use 0.01.",
    )

    # Confidence head.
    enable_confidence_head: bool = Field(
        default=True,
        description="Whether to attach the per-position acceptance-probability head.",
    )
    confidence_head_with_markov: bool = Field(
        default=True,
        description=(
            "Concatenate the Markov embedding with the backbone hidden state "
            "for confidence."
        ),
    )
    confidence_detach_features: bool = Field(
        default=False,
        description=(
            "Detach backbone and sequential features before ConfidenceHead. "
            "False lets confidence loss train the Markov path; "
            "True makes confidence a fully auxiliary observer."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _validate_architecture(cls, values):
        if isinstance(values, dict):
            validate_dspark_architecture(values)
        return values
