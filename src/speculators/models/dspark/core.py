"""Baseline DSpark: DFlash with Markov and confidence heads."""

from collections.abc import Callable
from typing import ClassVar

import torch
from torch.utils.checkpoint import checkpoint
from transformers import PretrainedConfig

from speculators.model import SpeculatorModel
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.dflash.target_distribution import project_target_distribution
from speculators.models.dspark.config import DSparkSpeculatorConfig
from speculators.models.dspark.metrics import (
    TokenOutputs,
    compute_metrics,
    compute_token_outputs,
    select_logged_metrics,
)
from speculators.models.dspark.model_definitions import ConfidenceHead, MarkovHead
from speculators.models.metrics import (
    LossConfig,
    resolve_loss_config,
    resolve_training_loss,
)
from speculators.models.utils import conditional_torch_compile

_DSPARK_PAPER_LOSS_FN = '{"ce": 0.1, "tv": 0.9}'
_DEFAULT_LOSS_CONFIG: LossConfig = resolve_loss_config(_DSPARK_PAPER_LOSS_FN)

__all__ = ["DSparkDraftModel"]


@SpeculatorModel.register("dspark")
class DSparkDraftModel(DFlashDraftModel):
    """Sequential Markov drafting with a confidence head."""

    config_class: ClassVar[type[DSparkSpeculatorConfig]] = DSparkSpeculatorConfig  # type: ignore[misc,assignment]

    def __init__(self, config: DSparkSpeculatorConfig) -> None:
        super().__init__(config=config)
        self._init_sequential_heads(config)

    def _init_sequential_heads(self, config: DSparkSpeculatorConfig) -> None:
        """Initialize the sequential and confidence heads."""
        hidden_size = config.transformer_layer_config.hidden_size
        self.markov_head: MarkovHead | None = None
        if config.markov_rank > 0:
            self.markov_head = MarkovHead(
                verifier_vocab_size=self.verifier_vocab_size,
                draft_vocab_size=self.draft_vocab_size,
                markov_rank=config.markov_rank,
                hidden_size=hidden_size,
                head_type=config.markov_head_type,
                init_std=config.markov_init_std,
            )
        self.confidence_head: ConfidenceHead | None = None
        if config.enable_confidence_head:
            if config.confidence_head_with_markov and self.markov_head is None:
                raise ValueError(
                    "confidence_head_with_markov=True requires an enabled Markov head."
                )
            sequential_dim = (
                config.markov_rank if config.confidence_head_with_markov else 0
            )
            self.confidence_head = ConfidenceHead(hidden_size + sequential_dim)

    @classmethod
    def from_training_args(
        cls,
        verifier_config: "PretrainedConfig",
        t2d: torch.Tensor | None = None,
        d2t: torch.Tensor | None = None,
        **kwargs,
    ) -> "DSparkDraftModel":
        """Create a DSpark model from training arguments (mirrors DFlash)."""
        kwargs.setdefault("block_size", 7)
        enable_confidence_head_arg = kwargs.get("enable_confidence_head")
        confidence_head_with_markov_arg = kwargs.get("confidence_head_with_markov")
        config = cls.config_class(
            **cls._build_base_config_kwargs("dspark", verifier_config, **kwargs),
            markov_rank=kwargs.get("markov_rank", 256),
            markov_head_type=kwargs.get("markov_head_type", "vanilla"),
            markov_init_std=(
                0.01 if kwargs.get("training_recipe") == "upstream" else None
            ),
            enable_confidence_head=(
                True
                if enable_confidence_head_arg is None
                else enable_confidence_head_arg
            ),
            confidence_head_with_markov=(
                True
                if confidence_head_with_markov_arg is None
                else confidence_head_with_markov_arg
            ),
        )

        model = cls(config=config)
        model.load_vocab_mappings(t2d, d2t)
        model.load_verifier_weights()
        return model

    @staticmethod
    def get_trainer_kwargs(**kwargs) -> tuple[dict, dict]:
        """Resolve DSpark's compound loss from ``--loss-fn``."""
        loss_config = resolve_training_loss(
            **{"loss_fn": _DSPARK_PAPER_LOSS_FN, **kwargs}
        )
        gamma = kwargs.get("dflash_decay_gamma", float(kwargs.get("block_size", 7)))
        max_anchors = kwargs.get("max_anchors", 3072)
        confidence_head_alpha = kwargs.get("confidence_head_alpha", 1.0)
        per_position_loss_weight = kwargs.get(
            "per_position_loss_weight", "fixed-exp-decay"
        )
        dpace_alpha = kwargs.get("dpace_alpha", 0.5)
        shared = {
            "loss_config": loss_config,
            "gamma": gamma,
            "max_anchors": max_anchors,
            "loss_chunk_size": kwargs.get("loss_chunk_size", 128),
            "confidence_head_alpha": confidence_head_alpha,
            "per_position_loss_weight": per_position_loss_weight,
            "dpace_alpha": dpace_alpha,
        }
        if kwargs.get("training_recipe") == "upstream":
            shared["tv_loss_fn"] = resolve_training_loss(**{**kwargs, "loss_fn": "tv"})[
                "tv"
            ][0]
        return dict(shared), dict(shared)

    @staticmethod
    def _confidence_features(
        hidden_states: torch.Tensor,
        sequential_states: torch.Tensor | None,
    ) -> torch.Tensor:
        """Build confidence features that retain gradients to the drafter."""
        if sequential_states is None:
            return hidden_states
        return torch.cat(
            [hidden_states, sequential_states.to(hidden_states.dtype)], dim=-1
        )

    def _project_token_outputs(
        self,
        hidden_blocks: torch.Tensor,
        prev_token_ids: torch.Tensor,
        prev_emb: torch.Tensor | None,
        teacher_hidden: torch.Tensor,
        loss_config: LossConfig,
        tv_loss_fn: Callable | None,
    ) -> tuple:
        """Project one complete block group; retain only small token outputs."""
        logits = self.lm_head(hidden_blocks)
        if self.markov_head is not None:
            logits = logits + self.markov_head.block_bias(
                prev_token_ids=prev_token_ids,
                hidden_states=hidden_blocks,
                prev_emb=prev_emb,
            )
        logits = logits.reshape(1, -1, self.draft_vocab_size)
        target_log_normalizer = target_argmax_ids = None
        # Teacher projection belongs inside the checkpoint too: passing its
        # vocabulary-sized result as an input would retain every chunk's logits.
        with torch.no_grad():
            if self.use_draft_vocab:
                if self.d2t is None:
                    raise RuntimeError(
                        "Pruned target statistics require vocabulary mappings"
                    )
                draft_token_ids = self.d2t + torch.arange(
                    self.draft_vocab_size, device=self.d2t.device
                )
                targets, target_log_normalizer, target_argmax_ids = (
                    project_target_distribution(
                        teacher_hidden,
                        self.verifier_lm_head,
                        draft_token_ids,
                        token_chunk_size=teacher_hidden.shape[1],
                    )
                )
            else:
                targets = self.verifier_lm_head(teacher_hidden)
        outputs = compute_token_outputs(
            logits,
            targets,
            loss_config,
            tv_loss_fn=tv_loss_fn,
            target_log_normalizer=target_log_normalizer,
            target_argmax_ids=target_argmax_ids,
        )
        # Non-reentrant checkpoint supports the dtype metadata as well as tensors.
        return (
            *(outputs.losses[name] for name in loss_config),
            outputs.accept_rate,
            outputs.pred_ids,
            outputs.target_ids,
            outputs.logits_dtype,
        )

    def _chunked_token_outputs(
        self,
        hidden_blocks: torch.Tensor,
        prev_token_ids: torch.Tensor,
        prev_emb: torch.Tensor | None,
        teacher_hidden: torch.Tensor,
        loss_config: LossConfig,
        tv_loss_fn: Callable | None,
        loss_chunk_size: int,
    ) -> TokenOutputs:
        # A recurrent Markov head carries state only within one complete block.
        blocks_per_chunk = max(1, loss_chunk_size // self.block_size)
        chunks = []
        for start in range(0, hidden_blocks.shape[0], blocks_per_chunk):
            end = start + blocks_per_chunk
            inputs = (
                hidden_blocks[start:end],
                prev_token_ids[start:end],
                prev_emb[start:end] if prev_emb is not None else None,
                teacher_hidden[:, start * self.block_size : end * self.block_size],
                loss_config,
                tv_loss_fn,
            )
            if torch.is_grad_enabled():
                # Bind tensors directly, without a loop closure or cached weights.
                # Device inputs preserve NPU autocast; these heads use no RNG.
                chunk = checkpoint(
                    self._project_token_outputs,
                    *inputs,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                chunk = self._project_token_outputs(*inputs)
            chunks.append(chunk)
        losses = {
            name: torch.cat([chunk[index] for chunk in chunks], dim=1)
            for index, name in enumerate(loss_config)
        }
        return TokenOutputs(
            losses=losses,
            accept_rate=torch.cat([chunk[-4] for chunk in chunks], dim=1),
            pred_ids=torch.cat([chunk[-3] for chunk in chunks], dim=1),
            target_ids=torch.cat([chunk[-2] for chunk in chunks], dim=1),
            logits_dtype=chunks[0][-1],
        )

    @conditional_torch_compile
    def forward(
        self,
        hidden_states: torch.Tensor,  # [1, total_seq_len, num_hidden*hidden_size]
        input_ids: torch.Tensor,  # [1, total_seq_len]
        loss_mask: torch.Tensor,  # [1, total_seq_len]
        verifier_last_hidden_states: torch.Tensor,  # [1, total_seq_len, hidden_size]
        document_ids: torch.Tensor,  # [1, total_seq_len]
        position_ids: torch.Tensor | None = None,  # [1, total_seq_len]
        loss_config: LossConfig | None = None,
        gamma: float = 7.0,
        max_anchors: int = 3072,
        loss_chunk_size: int = 128,
        confidence_head_alpha: float = 1.0,
        per_position_loss_weight: str = "fixed-exp-decay",
        dpace_alpha: float = 0.5,
        **kwargs,
    ):
        if loss_chunk_size < 0:
            raise ValueError("loss_chunk_size must be nonnegative")
        tv_loss_fn = kwargs.pop("tv_loss_fn", None)
        loss_config = loss_config or _DEFAULT_LOSS_CONFIG
        (
            hidden,
            logits,
            targets,
            aligned_loss_mask,
            anchored_block_indices,
            target_log_normalizer,
            target_argmax_ids,
        ) = self._backbone_forward(
            hidden_states,
            input_ids,
            loss_mask,
            verifier_last_hidden_states,
            document_ids,
            position_ids,
            max_anchors=max_anchors,
            project_logits=loss_chunk_size == 0,
            project_targets=loss_chunk_size == 0,
            **kwargs,
        )
        num_blocks = hidden.shape[1] // self.block_size
        block = self.block_size
        mask_tokens_size = num_blocks * block
        block_tokens = input_ids[0, anchored_block_indices].view(num_blocks, block)
        prev_token_ids = (
            block_tokens
            if self.config.sample_from_anchor
            else torch.cat([block_tokens[:, :1], block_tokens[:, :-1]], dim=1)
        )
        hidden_blocks = hidden.view(num_blocks, block, -1)
        prev_emb = None
        if self.markov_head is not None:
            prev_emb = self.markov_head.prev_embeddings(prev_token_ids)
        token_outputs = None
        if loss_chunk_size:
            token_outputs = self._chunked_token_outputs(
                hidden_blocks,
                prev_token_ids,
                prev_emb,
                targets,
                loss_config,
                tv_loss_fn,
                loss_chunk_size,
            )
            targets = None
        else:
            if logits is None:
                raise RuntimeError("Dense DSpark forward requires projected logits")
            if self.markov_head is not None:
                logits = (
                    logits.view(num_blocks, block, -1)
                    + self.markov_head.block_bias(
                        prev_token_ids=prev_token_ids,
                        hidden_states=hidden_blocks,
                        prev_emb=prev_emb,
                    )
                ).view(1, mask_tokens_size, -1)
        confidence_logits = None
        if self.confidence_head is not None:
            features = self._confidence_features(
                hidden_blocks,
                prev_emb if self.config.confidence_head_with_markov else None,
            )
            confidence_logits = self.confidence_head(features).reshape(
                1, mask_tokens_size
            )
        loss, metrics = compute_metrics(
            logits,
            targets,
            confidence_logits,
            aligned_loss_mask,
            block,
            loss_config=loss_config,
            gamma=gamma,
            confidence_head_alpha=confidence_head_alpha,
            per_position_loss_weight=per_position_loss_weight,
            dpace_alpha=dpace_alpha,
            sample_from_anchor=self.config.sample_from_anchor,
            tv_loss_fn=tv_loss_fn,
            target_log_normalizer=target_log_normalizer,
            target_argmax_ids=target_argmax_ids,
            confidence_diagnostics=False,
            token_outputs=token_outputs,
        )
        return None, loss, select_logged_metrics(metrics)
