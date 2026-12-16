from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar

import torch
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask, create_mask
from torch.utils.checkpoint import checkpoint
from transformers import PretrainedConfig
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
)

from speculators.model import DraftVocabMixin, SpeculatorModel
from speculators.models.attention import create_float_mask
from speculators.models.dflash.attention import create_anchor_block_mask_mod
from speculators.models.dflash.config import DFlashSpeculatorConfig
from speculators.models.dflash.model_definitions import (
    Qwen3DFlashDecoderLayer,
)
from speculators.models.dflash.target_distribution import project_target_distribution
from speculators.models.dflash.utils import (
    build_anchored_loss_mask,
    get_base_indices_for_anchored_blocks,
    select_anchors,
)
from speculators.models.utils import (
    flatten_rope_parameters,
    resolve_target_layer_ids,
    resolve_verifier_norm_class,
)

if TYPE_CHECKING:
    from speculators.models.sparse_teacher import SparseTeacher

# Build a sparse block mask without materializing the dense [Q, KV] grid.
_compiled_create_block_mask = torch.compile(create_block_mask)


class DFlashDraftModel(DraftVocabMixin, SpeculatorModel):
    """Internal anchored-block backbone for DSpark."""

    config_class: ClassVar[type[DFlashSpeculatorConfig]] = DFlashSpeculatorConfig  # type: ignore[misc]
    _needs_full_verifier_distribution: ClassVar[bool] = True
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3DFlashDecoderLayer"]
    _keys_to_ignore_on_load_missing: ClassVar[list[str]] = [  # type: ignore[misc]
        "embed_tokens.weight",
        "verifier_norm.weight",
        # verifier_lm_head is reloaded from the verifier (see load_verifier_weights)
        # and excluded on save, so it is expected to be absent from checkpoints.
        "verifier_lm_head.weight",
        "t2d",
        "d2t",
    ]
    _keys_to_ignore_on_save: ClassVar[list[str]] = [  # type: ignore[misc,assignment]
        "verifier_lm_head.weight",
        "verifier_norm.weight",
    ]

    t2d: torch.Tensor | None
    d2t: torch.Tensor | None

    def __init__(
        self,
        config: DFlashSpeculatorConfig,
    ) -> None:
        # Forcibly override config settings
        if config.transformer_layer_config._attn_implementation is None:  # noqa: SLF001
            config.transformer_layer_config._attn_implementation = (  # noqa: SLF001
                "simple_flex_attention"
            )
        self._attn_impl = config.transformer_layer_config._attn_implementation  # noqa: SLF001
        self._create_mask_fn = (
            _compiled_create_block_mask
            if self._attn_impl == "simple_flex_attention"
            else create_float_mask
            if self._attn_impl == "eager"
            else create_mask
        )
        super().__init__(config=config)
        # Runtime-only training policy: never changes saved architecture or weights.
        self.activation_checkpointing = False
        self.activation_checkpoint_layers: frozenset[int] | None = None
        self._init_vocab(config)

        tl_config = config.transformer_layer_config

        # Number of draft layers is encoded in transformer_layer_config
        num_draft_layers = tl_config.num_hidden_layers
        hidden_size = tl_config.hidden_size
        num_target_layers = len(self.target_layer_ids)
        self.block_size = config.block_size
        self.layers = nn.ModuleList(
            [
                self._make_decoder_layer(config, layer_idx)
                for layer_idx in range(num_draft_layers)
            ]
        )
        self.sliding_window = getattr(tl_config, "sliding_window", None)
        self.sliding_window_indices = [
            i
            for i, layer_type in enumerate(
                getattr(tl_config, "layer_types", None) or []
            )
            if layer_type == "sliding_attention"
        ]
        self.uses_sliding_window_attn = bool(self.sliding_window_indices)
        self.uses_full_attn = bool(num_draft_layers - len(self.sliding_window_indices))
        self.sliding_window_non_causal = config.sliding_window_non_causal

        self.norm = Qwen3RMSNorm(
            hidden_size,
            eps=config.transformer_layer_config.rms_norm_eps,  # type: ignore[arg-type]
        )
        self.rotary_emb = Qwen3RotaryEmbedding(
            flatten_rope_parameters(config.transformer_layer_config)
        )  # type: ignore[arg-type]

        self.fc = nn.Linear(
            num_target_layers * hidden_size,
            hidden_size,
            bias=False,
        )

        self.hidden_norm = Qwen3RMSNorm(
            hidden_size,
            eps=config.transformer_layer_config.rms_norm_eps,  # type: ignore[arg-type]
        )
        self.verifier_norm = resolve_verifier_norm_class(config)(
            hidden_size,
            eps=config.transformer_layer_config.rms_norm_eps,  # type: ignore[arg-type]
        )
        self.verifier_norm.weight.requires_grad = False

        self.post_init()
        # Verifier-owned weights are reconstructed on load. Keep a reduced-vocab
        # lm_head serialized because current runtimes cannot derive it from the
        # full verifier head.
        #
        # Shadow the ClassVar lists with per-instance copies so full- and
        # reduced-vocabulary siblings cannot mutate each other's save rules.
        keys_to_ignore_on_save = list(type(self)._keys_to_ignore_on_save)  # noqa: SLF001
        keys_to_ignore_on_load_missing = list(
            type(self)._keys_to_ignore_on_load_missing  # noqa: SLF001
        )
        keys_to_ignore_on_save.append("embed_tokens.weight")
        if not self.use_draft_vocab:
            keys_to_ignore_on_save.append("lm_head.weight")
            keys_to_ignore_on_load_missing.append("lm_head.weight")
        self.__dict__["_keys_to_ignore_on_save"] = keys_to_ignore_on_save
        self.__dict__["_keys_to_ignore_on_load_missing"] = (
            keys_to_ignore_on_load_missing
        )

    def _make_decoder_layer(
        self, config: DFlashSpeculatorConfig, layer_idx: int
    ) -> Qwen3DFlashDecoderLayer:
        return Qwen3DFlashDecoderLayer(config.transformer_layer_config, layer_idx)

    @property
    def target_layer_ids(self) -> list[int]:
        """Target layer IDs for auxiliary hidden states."""
        return self.config.aux_hidden_state_layer_ids

    def load_verifier_weights(self):
        """Reconstruct weights intentionally omitted from DFlash checkpoints."""
        self._load_verifier_weights(
            overwrite_embed_tokens=True,
            overwrite_lm_head=not self.use_draft_vocab,
        )

    @staticmethod
    def _build_base_config_kwargs(
        verifier_config: "PretrainedConfig",
        **kwargs,
    ) -> dict:
        """Build shared decoder and target settings for DSpark."""
        from speculators.config import SpeculatorsConfig  # noqa: PLC0415

        target_layer_ids = resolve_target_layer_ids(
            kwargs.get("target_layer_ids"), kwargs["verifier_name_or_path"]
        )
        verifier_config._attn_implementation = kwargs.get(  # noqa: SLF001
            "draft_attn_impl", "simple_flex_attention"
        )
        block_size = kwargs.get("block_size", 8)

        sample_from_anchor = kwargs.get("sample_from_anchor")
        if sample_from_anchor is None:
            sample_from_anchor = True

        # Calculate speculative tokens based on sample_from_anchor
        # False: anchor is bonus token (block_size - 1 tokens)
        # True: sample from anchor too (block_size tokens)
        speculative_tokens = block_size if sample_from_anchor else block_size - 1

        return {
            "transformer_layer_config": verifier_config,
            "draft_vocab_size": kwargs["draft_vocab_size"],
            "block_size": block_size,
            "aux_hidden_state_layer_ids": target_layer_ids,
            "target_hidden_state_format": kwargs.get(
                "target_hidden_state_format", "standard"
            ),
            "target_training_contract": kwargs.get("target_training_contract"),
            "mask_token_id": kwargs.get("mask_token_id"),
            "sliding_window_non_causal": kwargs.get("sliding_window_non_causal", False),
            "sample_from_anchor": sample_from_anchor,
            "speculators_config": SpeculatorsConfig.greedy_for_verifier(
                algorithm="dspark",
                speculative_tokens=speculative_tokens,
                verifier_name_or_path=kwargs["verifier_name_or_path"],
            ),
        }

    @property
    def mask_token_id(self) -> int:
        if self.config.mask_token_id is None:
            raise ValueError(
                "mask_token_id is not set on the config. "
                "Pass --mask-token-id during training or ensure the config "
                "was saved with mask_token_id set."
            )
        return self.config.mask_token_id

    @torch.compiler.disable
    def _create_attention_mask(
        self,
        document_ids: torch.Tensor,
        total_seq_len: int,
        anchor_positions: torch.Tensor,
        device: torch.device,
        sliding_window: int | None = None,
        sliding_window_non_causal: bool = False,
    ):
        mask_mod, q_len, kv_len = create_anchor_block_mask_mod(
            document_ids=document_ids.squeeze(0).to(device),
            total_seq_len=total_seq_len,
            anchor_positions=anchor_positions,
            block_size=self.block_size,
            sliding_window=sliding_window,
            sliding_window_non_causal=sliding_window_non_causal,
        )
        return self._create_mask_fn(
            mask_mod,
            B=None,
            H=None,
            Q_LEN=q_len,
            KV_LEN=kv_len,
            device=device,
        )

    @torch.compiler.disable
    def _build_attention_mask(self, loss_mask, max_anchors, document_ids, device):
        total_seq_len = loss_mask.shape[1]

        anchor_positions, anchor_valid = select_anchors(
            loss_mask, max_anchors, self.block_size, document_ids=document_ids
        )

        full_attn_mask = None
        if self.uses_full_attn:
            full_attn_mask = self._create_attention_mask(
                document_ids=document_ids,
                total_seq_len=total_seq_len,
                anchor_positions=anchor_positions,
                device=device,
                sliding_window=None,
            )

        sliding_window_attn_mask = None
        if self.uses_sliding_window_attn:
            sliding_window_attn_mask = self._create_attention_mask(
                document_ids=document_ids,
                total_seq_len=total_seq_len,
                anchor_positions=anchor_positions,
                device=device,
                sliding_window=self.sliding_window,
                sliding_window_non_causal=self.sliding_window_non_causal,
            )

        return full_attn_mask, sliding_window_attn_mask, anchor_positions, anchor_valid

    def _fuse_target_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project concatenated verifier states into the draft hidden space."""
        return self.hidden_norm(self.fc(hidden_states))

    def set_activation_checkpointing(
        self, enabled: bool, *, layer_ids: Sequence[int] | None = None
    ) -> None:
        """Select runtime-only decoder recomputation; ``None`` keeps all layers.

        An explicit empty sequence selects no layers. Sampling, heads and loss
        remain outside checkpointing, and model/checkpoint tensors are unchanged.
        """
        if layer_ids is not None and any(
            type(index) is not int or not 0 <= index < len(self.layers)
            for index in layer_ids
        ):
            raise ValueError(
                f"Checkpoint layer IDs must be integers in [0, {len(self.layers) - 1}]"
            )
        self.activation_checkpointing = enabled
        self.activation_checkpoint_layers = (
            None if layer_ids is None else frozenset(layer_ids)
        )

    def _backbone_forward(
        self,
        hidden_states: torch.Tensor,  # [1, total_seq_len, num_hidden*hidden_size]
        input_ids: torch.Tensor,  # [1, total_seq_len]
        loss_mask: torch.Tensor,  # [1, total_seq_len]
        verifier_last_hidden_states: "torch.Tensor | SparseTeacher",
        document_ids: torch.Tensor,  # [1, total_seq_len]
        position_ids: torch.Tensor | None = None,  # [1, total_seq_len]
        *,
        project_logits: bool = True,
        **kwargs,
    ):
        """Run the anchored-block draft transformer and optionally project logits.

        Returns ``(hidden, logits, targets, aligned_loss_mask,
        anchored_block_indices, target_log_normalizer, target_argmax_ids)``.
        The last two entries are only needed with a pruned vocabulary; otherwise
        they are ``None``. ``logits`` is ``None`` when
        ``project_logits=False`` so DSpark can correct hidden states before the
        single draft-vocabulary projection.
        """
        device = hidden_states.device
        total_seq_len = hidden_states.shape[1]
        num_anchors = kwargs.pop("max_anchors", 3072)

        if position_ids is None:
            position_ids = torch.arange(
                total_seq_len, dtype=torch.long, device=device
            ).unsqueeze(0)

        full_attn_mask, sliding_window_attn_mask, anchor_positions, anchor_valid = (
            self._build_attention_mask(loss_mask, num_anchors, document_ids, device)
        )

        mask_tokens_size = num_anchors * self.block_size

        mask_token_ids = torch.full(
            (1, mask_tokens_size),
            self.mask_token_id,
            dtype=torch.long,
            device=device,
        )  # shape: [1, num_anchors*block_size]
        mask_token_ids[:, :: self.block_size] = input_ids[:, anchor_positions]
        noise_embedding = self.embed_tokens(mask_token_ids)
        # shape: [1, num_anchors*block_size, hidden_size]

        fc_output = self._fuse_target_hidden(hidden_states)
        # shape: [1, total_seq_len, hidden_size]

        mask_position_ids = get_base_indices_for_anchored_blocks(
            position_ids[0, anchor_positions], self.block_size
        )
        position_ids = torch.cat([position_ids, mask_position_ids.unsqueeze(0)], dim=1)
        # shape: [1, total_seq_len + num_anchors*block_size]

        # the hidden_states shape doesn't match position_ids but doesn't need
        # to, as hidden_states is only used to set dtype and device in rotary_emb
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        anchored_block_indices = get_base_indices_for_anchored_blocks(
            anchor_positions, self.block_size
        )  # shape: [num_anchors*block_size]

        target_log_normalizer = None
        target_argmax_ids = None
        targets: torch.Tensor | SparseTeacher
        with torch.no_grad():
            target_positions = anchored_block_indices
            if not self.config.sample_from_anchor:
                target_positions = (target_positions - 1) % total_seq_len
            if isinstance(verifier_last_hidden_states, torch.Tensor):
                verifier_pre_lm_hidden = self.verifier_norm(
                    verifier_last_hidden_states[:, target_positions].to(
                        self.verifier_norm.weight.dtype
                    )
                )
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
                            verifier_pre_lm_hidden,
                            self.verifier_lm_head,
                            draft_token_ids,
                        )
                    )
                else:
                    targets = self.verifier_lm_head(verifier_pre_lm_hidden)
            else:
                # The cached teacher already includes normalization and projection.
                teacher = verifier_last_hidden_states
                if (
                    self.use_draft_vocab
                    or teacher.vocab_size != self.verifier_vocab_size
                ):
                    raise ValueError(
                        "Top-K teacher requires a matching full vocabulary"
                    )
                targets = teacher.select(target_positions)

        for layer_idx, layer in enumerate(self.layers):
            layer_kwargs = dict(
                attention_mask=sliding_window_attn_mask
                if layer_idx in self.sliding_window_indices
                else full_attn_mask,
                position_ids=position_ids,
                use_cache=False,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            if (
                self.activation_checkpointing
                and self.training
                and torch.is_grad_enabled()
                and (
                    self.activation_checkpoint_layers is None
                    or layer_idx in self.activation_checkpoint_layers
                )
            ):
                # Bind the module and this call's inputs directly (no loop closure).
                # Positional tensors let checkpoint detect NPU RNG/autocast state.
                # Call the module, not forward(), to retain FSDP's hooks.
                noise_embedding = checkpoint(
                    layer,
                    fc_output,
                    noise_embedding,
                    use_reentrant=False,
                    preserve_rng_state=True,
                    **layer_kwargs,
                )
            else:
                noise_embedding = layer(
                    target_hidden=fc_output,
                    hidden_states=noise_embedding,
                    **layer_kwargs,
                )

        hidden = self.norm(noise_embedding)
        logits = self.lm_head(hidden) if project_logits else None
        # shape when projected: [1, num_anchors*block_size, vocab_size]

        aligned_loss_mask = build_anchored_loss_mask(
            loss_mask,
            document_ids,
            anchor_positions,
            anchor_valid,
            self.block_size,
            sample_from_anchor=self.config.sample_from_anchor,
        )

        return (
            hidden,
            logits,
            targets,
            aligned_loss_mask,
            anchored_block_indices,
            target_log_normalizer,
            target_argmax_ids,
        )
