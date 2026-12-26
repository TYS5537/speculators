"""LEAGLE keeps physical depth, recurrence, and proposal length independent."""

from typing import Any, Literal

from pydantic import (
    Field,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)
from transformers import PretrainedConfig, Qwen3Config

from speculators.config import SpeculatorModelConfig


def validate_leagle_rollout(rollout: object, feedback: object) -> None:
    if feedback != "identity":
        raise ValueError(f"Unsupported LEAGLE latent_feedback={feedback!r}")
    if rollout is not False:
        raise ValueError(f"Unsupported LEAGLE latent_rollout={rollout!r}")


@SpeculatorModelConfig.register("leagle")
class LEagleSpeculatorConfig(SpeculatorModelConfig):
    speculators_model_type: Literal["leagle"] = "leagle"
    architectures: list[str] = Field(default_factory=lambda: ["LEagleDraftModel"])
    transformer_layer_config: PretrainedConfig = Field(default_factory=Qwen3Config)
    draft_vocab_size: int = Field(default=32000, gt=0)
    aux_hidden_state_layer_ids: list[int] | None = None
    num_loops: int = Field(
        default=1,
        ge=1,
        description="Shared stack or selected sublayer visits per token.",
    )
    loop_mode: Literal["full", "attn", "ffn"] = Field(
        default="full",
        description="full repeats the decoder stack; attn/ffn repeat that sublayer "
        "inside each physical layer, running the other sublayer once.",
    )
    norm_output: bool = Field(
        default=True,
        description="Feed normalized hidden states into the next token step.",
    )
    leagle_block_size: int = Field(
        default=1,
        gt=0,
        strict=True,
        description="Tokens predicted together per decoder call. 1 is token AR.",
    )
    independent_decoders: bool = Field(
        default=False, description="Use a separate decoder stack per draft position."
    )
    independent_fusion: bool = Field(
        default=False,
        description="Give each decoder private fusion matrices and RMSNorm layers.",
    )
    independent_heads: bool = Field(
        default=False,
        description="Learn separate low-rank output projections per draft position.",
    )
    num_step_decoders: int = Field(default=1, ge=1, strict=True)
    candidate_head: bool = Field(
        default=False, description="Train a low-rank candidate head."
    )
    candidate_rerank: bool = Field(
        default=True,
        description="With a candidate head: true trains auxiliary retrieval for "
        "exact rescoring; false trains the low-rank head as the main output.",
    )
    candidate_head_rank: int = Field(default=256, gt=0)
    candidate_head_top_k: int = Field(default=128, gt=0)
    candidate_head_loss_weight: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    candidate_head_chunk_size: int = Field(default=32, gt=0)

    @field_serializer("transformer_layer_config")
    def serialize_transformer_config(self, value: PretrainedConfig) -> dict:
        return value.to_diff_dict()

    @field_validator("transformer_layer_config", mode="before")
    @classmethod
    def validate_transformer_config(cls, value: Any) -> PretrainedConfig:
        if isinstance(value, dict):
            if value.get("model_type", "qwen3") != "qwen3":
                raise ValueError("LEAGLE currently requires a Qwen3 draft decoder")
            return Qwen3Config(**value)
        return value

    @model_validator(mode="after")
    def validate_architecture(self) -> "LEagleSpeculatorConfig":
        validate_leagle_rollout(
            getattr(self, "latent_rollout", False),
            getattr(self, "latent_feedback", "identity"),
        )
        decoder = self.transformer_layer_config
        if decoder.model_type != "qwen3":
            raise ValueError("LEAGLE currently requires a Qwen3 draft decoder")
        if decoder.num_hidden_layers < 1:
            raise ValueError("LEAGLE needs at least one physical decoder layer")
        if self.draft_vocab_size > decoder.vocab_size:
            raise ValueError("Draft vocabulary cannot exceed the verifier vocabulary")
        self._validate_step_decoders()
        if self.candidate_head:
            if self.candidate_head_rank > min(
                decoder.hidden_size, self.draft_vocab_size
            ):
                raise ValueError(
                    "Candidate rank cannot exceed hidden size or draft vocab"
                )
            if self.candidate_head_top_k > self.draft_vocab_size:
                raise ValueError("Candidate top_k cannot exceed the draft vocabulary")
        layers = self.aux_hidden_state_layer_ids
        if layers is not None and (
            not layers or min(layers) < 0 or len(set(layers)) != len(layers)
        ):
            raise ValueError("Auxiliary layer IDs must be nonempty, distinct and >= 0")
        return self

    def _validate_step_decoders(self):
        if self.independent_heads and not (
            self.independent_decoders
            and self.candidate_head
            and not self.candidate_rerank
        ):
            raise ValueError(
                "Independent heads require independent_decoders and low-rank output"
            )
        if not self.independent_decoders:
            if self.independent_fusion:
                raise ValueError("Independent fusion requires independent_decoders")
            if self.num_step_decoders != 1:
                raise ValueError("Multiple step decoders require independent_decoders")
            return
        if self.leagle_block_size != 1:
            raise ValueError("Independent decoders require leagle_block_size=1")
        if self.candidate_head and self.candidate_rerank:
            raise ValueError("Independent decoders do not support candidate reranking")

    @model_serializer(mode="wrap")
    def serialize_config(self, handler):
        config = handler(self)
        config.pop("latent_rollout", None)
        config.pop("latent_feedback", None)
        config.pop("feedback_rank", None)
        if not self.independent_decoders:
            config.pop("independent_decoders", None)
            config.pop("num_step_decoders", None)
        if not self.independent_fusion:
            config.pop("independent_fusion", None)
        if not self.independent_heads:
            config.pop("independent_heads", None)
        return config

    @property
    def draft_variant(self) -> str:
        """Display name only. Both layouts keep the same checkpoint format."""
        return "DAL" if self.independent_decoders else "LEAGLE"

    @property
    def target_vocab_size(self) -> int:
        return self.transformer_layer_config.vocab_size

    @property
    def context_layer_count(self) -> int:
        """Number of distinct projections of the verified prefix."""
        return self.transformer_layer_config.num_hidden_layers * self.num_step_decoders

    @property
    def effective_depth(self) -> int:
        """Maximum logical sublayer depth; use attention_depth to size KV caches."""
        return self.transformer_layer_config.num_hidden_layers * self.num_loops

    @property
    def attention_depth(self) -> int:
        layers = self.transformer_layer_config.num_hidden_layers
        return layers if self.loop_mode == "ffn" else layers * self.num_loops

    @property
    def ffn_depth(self) -> int:
        layers = self.transformer_layer_config.num_hidden_layers
        return layers if self.loop_mode == "attn" else layers * self.num_loops

    @property
    def attention_layer_indices(self) -> tuple[int, ...]:
        """Physical layer owning each draft cache, in execution order."""
        layers = range(self.transformer_layer_config.num_hidden_layers)
        if self.loop_mode == "full":
            return tuple(layers) * self.num_loops
        repeats = self.num_loops if self.loop_mode == "attn" else 1
        return tuple(index for index in layers for _ in range(repeats))

    @property
    def loop_supervision_count(self) -> int:
        layers = self.transformer_layer_config.num_hidden_layers
        return (self.num_loops - 1) * (1 if self.loop_mode == "full" else layers)
