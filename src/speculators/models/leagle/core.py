"""EAGLE-style token/state recurrence with DFlash-style target KV injection."""

import logging
import math
from copy import deepcopy
from typing import ClassVar

import torch
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask, create_mask
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, Qwen3RotaryEmbedding

from speculators.config import SpeculatorsConfig
from speculators.model import DraftVocabMixin, SpeculatorModel
from speculators.models.attention import create_float_mask
from speculators.models.leagle.attention import (
    DecodePlan,
    rollout_mask,
    trajectory_mask,
)
from speculators.models.leagle.block import BlockHead, pool_block_embeddings
from speculators.models.leagle.cache import (
    InplaceStepKV,
    ReusableDraftKV,
    StaticDraftKV,
)
from speculators.models.leagle.candidate_head import LowRankCandidateHead
from speculators.models.leagle.candidate_training import CandidateOnlyObjective
from speculators.models.leagle.config import LEagleSpeculatorConfig
from speculators.models.leagle.model_definitions import DraftKV, LEagleDecoderLayer
from speculators.models.leagle.objective import TrainingObjective
from speculators.models.leagle.options import TRAINING_DEFAULTS
from speculators.models.leagle.output_head import (
    share_output_head,
    validate_shared_output_head,
)
from speculators.models.leagle.proposal_probs import DraftProbabilities
from speculators.models.leagle.sparse_attention import (
    TrajectoryAttention,
    TrajectoryMaskCache,
)
from speculators.models.leagle.sparse_candidates import SparseCandidateLogits
from speculators.models.leagle.svd_head import SVDCandidateHead
from speculators.models.leagle.training import sample_training_anchors
from speculators.models.metrics import resolve_training_loss
from speculators.models.sparse_teacher import SparseTeacher
from speculators.models.utils import (
    flatten_rope_parameters,
    resolve_target_layer_ids,
    validate_kv_reuse_rope,
)
from speculators.proposals import GreedyTokenProposalConfig
from speculators.proposals.sampling import sample_from_logits, validate_temperature
from speculators.train.leagle_optimizations import resolve_optimization_groups

logger = logging.getLogger(__name__)

_FUSION_NAMES = ("fc", "hidden_norm", "embed_norm", "state_norm", "input_fc", "norm")


@SpeculatorModel.register("leagle")
class LEagleDraftModel(DraftVocabMixin, SpeculatorModel):
    config_class: ClassVar[type[LEagleSpeculatorConfig]] = LEagleSpeculatorConfig
    _no_split_modules = ["LEagleDecoderLayer"]
    _keys_to_ignore_on_load_missing: ClassVar[list[str]] = [
        "verifier_norm.weight",
        "verifier_lm_head.weight",
        "t2d",
        "d2t",
    ]
    _keys_to_ignore_on_save: ClassVar[list[str]] = [
        "verifier_norm.weight",
        "verifier_lm_head.weight",
    ]

    def __init__(self, config: LEagleSpeculatorConfig):
        decoder = config.transformer_layer_config
        if decoder._attn_implementation is None:  # noqa: SLF001
            decoder._attn_implementation = "simple_flex_attention"  # noqa: SLF001
        self._attn_impl = decoder._attn_implementation  # noqa: SLF001
        if self._attn_impl not in {"eager", "sdpa", "simple_flex_attention"}:
            raise ValueError("LEAGLE supports eager, sdpa or simple_flex_attention")
        super().__init__(config)
        self._init_vocab(config)
        if not config.aux_hidden_state_layer_ids:
            raise ValueError("LEAGLE requires explicit auxiliary target layer IDs")
        width = self.hidden_size
        eps = decoder.rms_norm_eps
        # Preserve the original names and optimizer parameter order for position 1.
        fusion = self._new_fusion()
        self.fc = fusion.fc
        self.hidden_norm = fusion.hidden_norm
        self.embed_norm = fusion.embed_norm
        self.state_norm = fusion.state_norm
        self.input_fc = fusion.input_fc
        # Keep the original layers.* keys for the shared model and position 1.
        self.layers = self._new_decoder()
        self.step_decoders = nn.ModuleList(
            self._new_decoder() for _ in range(1, config.num_step_decoders)
        )
        self.norm = fusion.norm
        # The first position retains the original top-level checkpoint keys.
        self.step_fusions = nn.ModuleList()
        if config.independent_fusion:
            for _ in range(1, config.num_step_decoders):
                self._append_fusion()
        self.verifier_norm = Qwen3RMSNorm(width, eps=eps)
        self.verifier_norm.requires_grad_(False)
        self.rotary_emb = Qwen3RotaryEmbedding(flatten_rope_parameters(decoder))
        self.activation_checkpointing = False
        self.activation_checkpoint_layers: frozenset[int] | None = None
        self.post_init()
        self.candidate_head = None
        if config.candidate_head:
            # Build the head after backbone initialization and isolate its RNG:
            # adding the auxiliary objective must not change the seeded backbone.
            with torch.random.fork_rng(devices=[]):
                self.candidate_head = self._new_candidate_head()
        # Keep candidate_head.* as position 1, including in one-step checkpoints.
        self.step_heads = nn.ModuleList()
        if config.independent_heads:
            for _ in range(1, config.num_step_decoders):
                self.step_heads.append(deepcopy(self.candidate_head))
        self.candidate_head_enabled = config.candidate_head
        self.candidate_head_only = False
        self.svd_candidate_head = None
        self.candidate_rerank = config.candidate_rerank
        self.candidate_top_k = config.candidate_head_top_k
        self.sparse_candidates = False
        self.static_kv = False
        self.reuse_rollout_buffers = False
        self.inplace_step_kv = False
        self.shared_rollout = False
        self.swa_window_kv = False
        self.swa_ring_kv = False
        self.decode_attention = False
        self.fused_input = False
        self.fast_temp_one = False
        self.fused_sampling = False
        self.skip_prob_diagnostics = False
        self.fused_ffn = False
        self.fused_qk_rope = False
        self.fused_add_rms_norm = False
        self.reuse_draft_probs = False
        self.reduce_host_sync = False
        self.static_target_kv = False
        self.selective_target_hidden_states = False
        self._inference_shared_output = False
        self._inference_block_size = None
        self.block_head = None
        if config.leagle_block_size > 1:
            self._init_block_head(config.leagle_block_size)
        self.prepare_step_decoder_training()

    def _new_decoder(self):
        decoder = self.config.transformer_layer_config
        return nn.ModuleList(
            LEagleDecoderLayer(decoder, i) for i in range(decoder.num_hidden_layers)
        )

    def _new_fusion(self):
        width = self.hidden_size
        eps = self.config.transformer_layer_config.rms_norm_eps
        return nn.ModuleDict(
            {
                "fc": nn.Linear(len(self.target_layer_ids) * width, width, bias=False),
                "hidden_norm": Qwen3RMSNorm(width, eps=eps),
                "embed_norm": Qwen3RMSNorm(width, eps=eps),
                "state_norm": Qwen3RMSNorm(width, eps=eps),
                "input_fc": nn.Linear(2 * width, width, bias=False),
                "norm": Qwen3RMSNorm(width, eps=eps),
            }
        )

    def _new_candidate_head(self):
        return LowRankCandidateHead(
            self.hidden_size,
            self.draft_vocab_size,
            self.config.candidate_head_rank,
            initializer_range=self.config.transformer_layer_config.initializer_range,
        )

    def iter_context_layers(self):
        """Iterate physical layers in the order used by the verified KV cache."""
        yield from self.layers
        for stack in self.step_decoders:
            yield from stack

    def _append_fusion(self):
        source = self.step_fusions[-1] if self.step_fusions else self
        self.step_fusions.append(
            nn.ModuleDict(
                {name: deepcopy(getattr(source, name)) for name in _FUSION_NAMES}
            )
        )

    def _fusion(self, step):
        return (
            self.step_fusions[step - 1]
            if step and self.config.independent_fusion
            else self
        )

    def project_context(self, hidden_states, step=0):
        """Fuse verifier features for a single draft position (zero-based)."""
        fusion = self._fusion(step)
        return fusion.hidden_norm(fusion.fc(hidden_states))

    def head_for_step(self, step):
        """Select the learned output projections for a zero-based token position."""
        if step and self.config.independent_heads:
            return self.step_heads[step - 1]
        return self.candidate_head

    def _copy_last_position(self):
        last = self.step_decoders[-1] if self.step_decoders else self.layers
        self.step_decoders.append(deepcopy(last))
        if self.config.independent_fusion:
            self._append_fusion()
        if self.config.independent_heads:
            previous = self.head_for_step(self.config.num_step_decoders - 1)
            self.step_heads.append(deepcopy(previous))

    def _append_fresh_position(self):
        # Stages restart with the same seed. Give each position its own repeatable
        # initialization without advancing the training or sampler RNG.
        seed = (torch.initial_seed() + self.config.num_step_decoders) % (2**64)
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.default_generator.manual_seed(seed)
            reference = self.fc.weight
            decoder = self._new_decoder().apply(self._initialize_weights)
            self.step_decoders.append(decoder.to(reference))
            if self.config.independent_fusion:
                fusion = self._new_fusion().apply(self._initialize_weights)
                self.step_fusions.append(fusion.to(reference))
            if self.config.independent_heads:
                self.step_heads.append(self._new_candidate_head().to(reference))

    def add_step_decoder(self, *, copy_previous=True):
        """Initialize one new position before optimizer setup."""
        if not self.config.independent_decoders:
            raise ValueError("Growing the decoder chain requires independent_decoders")
        if self.leagle_joint_training:
            raise ValueError("Cannot grow the decoder chain during joint training")
        if copy_previous:
            self._copy_last_position()
        else:
            self._append_fresh_position()
        self.config.num_step_decoders += 1
        proposals = self.config.speculators_config
        if proposals is not None:
            for proposal in proposals.proposal_methods:
                if isinstance(proposal, GreedyTokenProposalConfig):
                    proposal.speculative_tokens = self.config.num_step_decoders
        self.prepare_step_decoder_training()

    def prepare_step_decoder_training(self, *, joint=False):
        """Select the newest position or all position-specific weights for training."""
        if joint and not (self.config.independent_decoders and self.step_decoders):
            raise ValueError("Joint training requires multiple independent decoders")
        # The training policy belongs to the run, not to the exported architecture.
        self.leagle_joint_training = joint
        if not self.step_decoders:
            return
        self.requires_grad_(False)
        if joint:
            self.layers.requires_grad_(True)
            self.step_decoders.requires_grad_(True)
            if self.step_heads:
                self.candidate_head.requires_grad_(True)
                self.step_heads.requires_grad_(True)
            if self.step_fusions:
                for name in _FUSION_NAMES:
                    getattr(self, name).requires_grad_(True)
                self.step_fusions.requires_grad_(True)
        else:
            self.step_decoders[-1].requires_grad_(True)
            if self.step_heads:
                self.step_heads[-1].requires_grad_(True)
            if self.step_fusions:
                self.step_fusions[-1].requires_grad_(True)
        self.train(self.training)

    def _init_block_head(self, size):
        weight = self.input_fc.weight
        self.block_head = BlockHead(
            self.hidden_size,
            size,
            self.config.transformer_layer_config.initializer_range,
        ).to(device=weight.device, dtype=weight.dtype)

    def enable_block_training(self, size: int) -> None:
        """Upgrade a fully loaded AR model before wrapping or building optimizers."""
        if type(size) is not int or size < 1:
            raise ValueError("LEAGLE block size must be a positive integer")
        if size == self.config.leagle_block_size:
            return
        if self.config.independent_decoders:
            raise ValueError("Independent decoders require block size 1")
        if self.block_head is not None or self.candidate_head_only:
            raise ValueError("Only an AR backbone can initialize block training")
        self._init_block_head(size)
        self.config.leagle_block_size = size
        self._inference_block_size = None

    def set_inference_block_size(self, size: int | None) -> None:
        """Limit proposal width without changing the checkpoint or training."""
        maximum = self.config.leagle_block_size
        if size is not None and (type(size) is not int or not 1 <= size <= maximum):
            raise ValueError(f"LEAGLE inference block size must be in [1, {maximum}]")
        self._inference_block_size = size

    def set_inference_optimizations(
        self,
        *,
        sparse_candidates=False,
        static_kv=False,
        reuse_rollout_buffers=False,
        inplace_step_kv=False,
        shared_rollout=False,
        swa_window_kv=False,
        swa_ring_kv=False,
        decode_attention=False,
        fused_input=False,
        fast_temp_one=False,
        fused_sampling=False,
        skip_prob_diagnostics=False,
        fused_ffn=False,
        fused_qk_rope=False,
        fused_add_rms_norm=False,
        reuse_draft_probs=False,
        reduce_host_sync=False,
        static_target_kv=False,
        selective_target_hidden_states=False,
        share_output_head=False,
    ):
        if sparse_candidates and not self.candidate_head_enabled:
            raise ValueError("Sparse candidates require an enabled candidate head")
        if sparse_candidates and not self.candidate_rerank:
            raise ValueError("Sparse candidates require candidate reranking")
        shared_rollout = shared_rollout or fused_qk_rope or swa_ring_kv
        if shared_rollout and self.config.independent_decoders:
            raise ValueError("Shared rollout requires a shared LEAGLE decoder")
        if inplace_step_kv and not self.config.independent_decoders:
            raise ValueError("In-place step KV requires independent decoders")
        static_kv = static_kv or shared_rollout or inplace_step_kv
        reuse_rollout_buffers = reuse_rollout_buffers or inplace_step_kv or swa_ring_kv
        if static_kv:
            validate_kv_reuse_rope(self.rotary_emb)
        if reuse_rollout_buffers and not static_kv:
            raise ValueError("Rollout buffer reuse requires static KV")
        self.sparse_candidates = sparse_candidates
        self.static_kv = static_kv
        self.reuse_rollout_buffers = reuse_rollout_buffers
        self.inplace_step_kv = inplace_step_kv
        self.reduce_host_sync = reduce_host_sync
        self.reuse_draft_probs = reuse_draft_probs or fused_sampling
        self.swa_window_kv = swa_window_kv or swa_ring_kv or decode_attention
        self.swa_ring_kv = swa_ring_kv
        self.decode_attention = decode_attention
        self.fused_input = fused_input
        self.fast_temp_one = fast_temp_one
        self.fused_sampling = fused_sampling
        self.skip_prob_diagnostics = skip_prob_diagnostics
        self.shared_rollout = shared_rollout
        self.fused_ffn = fused_ffn
        self.fused_qk_rope = fused_qk_rope
        self.fused_add_rms_norm = fused_add_rms_norm
        self._configure_inference_projections()
        self.static_target_kv = static_target_kv
        self.selective_target_hidden_states = selective_target_hidden_states
        if share_output_head:
            self.share_output_head()
        elif self._inference_shared_output:
            self.verifier_lm_head.weight = nn.Parameter(
                self.lm_head.weight.detach().clone(), requires_grad=False
            )
        self._inference_shared_output = share_output_head

    @property
    def target_layer_ids(self) -> list[int]:
        return self.config.aux_hidden_state_layer_ids

    @property
    def low_rank_main(self) -> bool:
        """Training architecture, independent of inference-time scoring overrides."""
        return self.config.candidate_head and not self.config.candidate_rerank

    def _configure_inference_projections(self):
        # Frozen positions can remain in eval mode during step-wise training.
        for layer in self.iter_context_layers():
            layer.set_fused_ffn(self.fused_ffn and not self.training)
            layer.set_fused_qkv(self.shared_rollout and not self.training)
            layer.self_attn.fused_qk_rope = self.fused_qk_rope and not self.training
            layer.set_fused_add_rms_norm(self.fused_add_rms_norm and not self.training)

    def train(self, mode=True):
        super().train(mode)
        if (
            getattr(self, "fused_ffn", False)
            or getattr(self, "shared_rollout", False)
            or getattr(self, "fused_add_rms_norm", False)
        ):
            self._configure_inference_projections()
        if getattr(self, "candidate_head_only", False):
            for name, module in self.named_children():
                if name != "candidate_head":
                    module.eval()
        if getattr(self, "step_decoders", None) and not self.leagle_joint_training:
            self.layers.eval()
            if self.candidate_head is not None:
                self.candidate_head.eval()
            for name in _FUSION_NAMES:
                getattr(self, name).eval()
            for stacks in (self.step_decoders, self.step_fusions, self.step_heads):
                for stack in list(stacks)[:-1]:
                    stack.eval()
        return self

    def share_output_head(self):
        return share_output_head(self)

    def validate_shared_output_head(self, reference):
        validate_shared_output_head(self, reference)

    def set_svd_candidate_head(self, rank: int, *, top_k: int = 128):
        """Derive an inference head without changing model config or saved weights."""
        if self.training:
            raise ValueError("SVD candidate heads require model.eval(); inference only")
        if type(top_k) is not int or not 1 <= top_k <= self.draft_vocab_size:
            raise ValueError("Candidate top_k must be in [1, draft_vocab_size]")
        self.svd_candidate_head = SVDCandidateHead(self.lm_head.weight, rank).eval()
        self.set_candidate_head(True, top_k=top_k, rerank=True)

    def set_candidate_head(
        self,
        enabled: bool,
        *,
        top_k: int | None = None,
        rerank: bool | None = None,
    ):
        """Select proposal scoring without changing the saved training architecture."""
        selected_rerank = self.candidate_rerank if rerank is None else rerank
        if rerank is True and not enabled:
            raise ValueError("Candidate reranking requires an enabled candidate head")
        if enabled and not selected_rerank:
            if top_k is not None:
                raise ValueError("Candidate top_k requires candidate reranking")
            if self.sparse_candidates:
                raise ValueError("Sparse candidates require candidate reranking")
        if enabled:
            head = (
                self.svd_candidate_head
                if self.svd_candidate_head is not None
                else self.candidate_head
            )
            if head is None:
                raise ValueError(
                    "Checkpoint has no candidate head. "
                    "Train LEAGLE with --candidate-head."
                )
            default_top_k = (
                self.candidate_top_k
                if self.svd_candidate_head is not None
                else self.config.candidate_head_top_k
            )
            selected = default_top_k if top_k is None else top_k
            if not 1 <= selected <= self.draft_vocab_size:
                raise ValueError("Candidate top_k must be in [1, draft_vocab_size]")
            if self.svd_candidate_head is None:
                self._validate_learned_heads()
            else:
                head.validate_weights()
            self.candidate_top_k = selected
        elif top_k is not None:
            raise ValueError("Candidate top_k requires an enabled candidate head")
        self.candidate_head_enabled = enabled
        self.candidate_rerank = selected_rerank

    def _validate_learned_heads(self):
        self.candidate_head.validate_weights()
        for head in self.step_heads:
            head.validate_weights()

    def _prepare_checkpoint_state_dict(self, state):
        """Check decoder coverage before the trainer's non-strict state load."""
        if self.config.independent_decoders:
            expected = {name for name, _ in self.named_parameters()}
            for name in expected.symmetric_difference(state):
                self._validate_decoder_key(
                    name, "missing" if name in expected else "unexpected"
                )
        return state

    def _validate_decoder_key(self, name, kind):
        if (
            name.startswith(("step_decoders.", "step_fusions.", "step_heads."))
            or (self.config.independent_heads and name.startswith("candidate_head."))
            or (self.config.independent_decoders and name.startswith("layers."))
            or (
                self.config.independent_fusion
                and name.partition(".")[0] in _FUSION_NAMES
            )
        ):
            raise ValueError(
                f"Incompatible LEAGLE step decoder weights ({kind}: {name})"
            )

    def _prepare_missing_checkpoint_weights(self, loading_info):
        for kind in ("missing_keys", "unexpected_keys", "mismatched_keys"):
            for key in loading_info.get(kind, []):
                name = key[0] if isinstance(key, tuple) else key
                if name.startswith("block_head."):
                    raise ValueError(
                        f"Incompatible LEAGLE block head weights ({kind}: {name})"
                    )
                self._validate_decoder_key(name, kind)
        if self.candidate_head is None:
            if any(
                key.startswith("candidate_head.")
                for key in loading_info.get("unexpected_keys", [])
            ):
                raise ValueError(
                    "Candidate head weights require candidate_head=true in config"
                )
            return
        missing = loading_info.get("missing_keys", [])
        mismatched = loading_info.get("mismatched_keys", [])
        invalid = [
            *missing,
            *(key[0] if isinstance(key, tuple) else key for key in mismatched),
        ]
        if any(key.startswith("candidate_head.") for key in invalid):
            raise ValueError("Checkpoint is missing compatible candidate head weights")
        self._validate_learned_heads()
        if self.step_decoders:
            self.prepare_step_decoder_training(joint=self.leagle_joint_training)
        else:
            self.candidate_head.requires_grad_(True)

    def gradient_clip_groups(self):
        """Clip the auxiliary head separately so it cannot rescale backbone updates."""
        if self.candidate_head_only:
            return [list(self.candidate_head.parameters())]
        if self.candidate_head is None or self.low_rank_main:
            return [list(self.parameters())]
        backbone = [
            p
            for name, p in self.named_parameters()
            if not name.startswith("candidate_head.")
        ]
        return [backbone, list(self.candidate_head.parameters())]

    def set_activation_checkpointing(self, enabled: bool, *, layer_ids=None):
        selected = None if layer_ids is None else frozenset(layer_ids)
        if selected is not None and any(
            i < 0 or i >= len(self.layers) for i in selected
        ):
            raise ValueError("Checkpoint layer IDs must index physical decoder layers")
        self.activation_checkpointing = enabled
        self.activation_checkpoint_layers = selected

    def _create_mask(self, mask_mod, query_length, kv_length, device):
        factory = (
            create_block_mask
            if self._attn_impl == "simple_flex_attention"
            else create_float_mask
            if self._attn_impl == "eager"
            else create_mask
        )
        return factory(
            mask_mod,
            B=1,
            H=None,
            Q_LEN=query_length,
            KV_LEN=kv_length,
            device=device,
        )

    def _position_embeddings(
        self, hidden, context_positions, query_positions, context_kv, sampled, step
    ):
        positions = (
            torch.cat([context_positions, query_positions], dim=-1)
            if context_kv is None
            else query_positions
        )
        rope_type = self.rotary_emb.rope_type
        if sampled and ("dynamic" in rope_type or rope_type == "longrope"):
            # Match the full batch's frequency scale even when its furthest
            # query was not sampled. Context rows precede their anchor by one.
            full_max = context_positions.amax(dim=-1, keepdim=True) + step + 1
            positions = torch.cat([positions, full_max], dim=-1)
            return tuple(value[:, :-1] for value in self.rotary_emb(hidden, positions))
        return self.rotary_emb(hidden, positions)

    def _fuse_input(self, token_ids, state, fusion):
        if (
            self.fused_input
            and not self.training
            and not torch.is_grad_enabled()
            and token_ids.shape == (1, 1)
            and state.shape[:2] == (1, 1)
            and (self._inference_block_size or self.config.leagle_block_size) == 1
        ):
            from .fused_input import fused_input  # noqa: PLC0415

            return fusion.input_fc(
                fused_input(token_ids, state, self.embed_tokens, fusion)
            )
        embeddings = self.embed_tokens(token_ids)
        if embeddings.ndim > state.ndim:
            embeddings = pool_block_embeddings(embeddings)
        return fusion.input_fc(
            torch.cat([fusion.embed_norm(embeddings), fusion.state_norm(state)], dim=-1)
        )

    def _step(
        self,
        token_ids,
        state,
        context,
        context_positions,
        query_positions,
        masks,
        caches,
        context_kv=None,
        use_candidate_head=False,
        training_context_cache=None,
        compute_logits=True,
        selective_checkpoint=False,
        low_rank_output=False,
        loop_hs_loss=None,
        ttt_step=0,
        sampled=False,
        block_width=1,
        position_embeddings=None,
        fuse_output_norm=False,
    ):
        fusion = self._fusion(ttt_step)
        hidden = self._fuse_input(token_ids, state, fusion)
        position_embeddings = position_embeddings or self._position_embeddings(
            hidden, context_positions, query_positions, context_kv, sampled, ttt_step
        )
        next_caches: list[DraftKV | StaticDraftKV] = []
        full_loop = self.config.loop_mode == "full"
        attention_loops = (
            self.config.num_loops if self.config.loop_mode == "attn" else 1
        )
        layer_options = (
            {}
            if full_loop
            else {
                "loop_mode": self.config.loop_mode,
                "num_loops": self.config.num_loops,
                "return_loop_hidden": loop_hs_loss is not None,
            }
        )
        position = ttt_step if self.config.independent_decoders else 0
        stack = self.layers if position == 0 else self.step_decoders[position - 1]
        # Only the last full-stack visit feeds the output norm directly.
        final_depth = self.config.attention_depth - 1 if fuse_output_norm else -1
        for loop in range(self.config.num_loops if full_loop else 1):
            for index, layer in enumerate(stack):
                logical_depth = loop * len(stack) + index
                mask = masks[layer.self_attn.sliding_window]
                layer_args = (
                    context,
                    hidden,
                    position_embeddings,
                    mask,
                    caches[logical_depth]
                    if full_loop
                    else caches[
                        index * attention_loops : (index + 1) * attention_loops
                    ],
                )
                if context_kv is not None:
                    # Target context and projection weights are shared by loops;
                    # only the synthetic draft KV remains per logical depth.
                    layer_args = (
                        *layer_args,
                        context_kv[position * len(stack) + index],
                    )
                elif training_context_cache is not None:
                    layer_args = (*layer_args, training_context_cache[index], True)
                options = (
                    {"output_norm": fusion.norm}
                    if logical_depth == final_depth
                    else layer_options
                )
                result = self._run_layer(
                    layer, index, layer_args, selective_checkpoint, options
                )
                hidden, present = result[:2]
                if training_context_cache is not None:
                    training_context_cache[index] = result[2]
                if full_loop:
                    next_caches.append(present)
                else:
                    next_caches.extend(present)
                    if loop_hs_loss is not None:
                        for intermediate in result[-1]:
                            loop_hs_loss.add(intermediate, ttt_step)
            if (
                full_loop
                and loop_hs_loss is not None
                and loop + 1 < self.config.num_loops
            ):
                loop_hs_loss.add(hidden, ttt_step)
        rows = hidden.shape[1]
        hidden = self.block_head(hidden, block_width) if block_width > 1 else hidden
        normalized = result[-1] if fuse_output_norm else fusion.norm(hidden)
        logits = (
            self.head_for_step(ttt_step).coarse_logits(normalized)
            if compute_logits and low_rank_output
            else self._output_logits(normalized, use_candidate_head, ttt_step)
            if compute_logits
            else None
        )
        state = normalized if self.config.norm_output else hidden
        # Only the last predicted state crosses a block boundary.
        state = state[:, -rows:] if block_width > 1 else state
        return logits, state, next_caches, normalized

    def _run_layer(self, layer, index, arguments, selective_checkpoint, options):
        recompute = (
            self.training
            and torch.is_grad_enabled()
            and not self.candidate_head_only
            and self.activation_checkpointing
            and (
                self.activation_checkpoint_layers is None
                or index in self.activation_checkpoint_layers
            )
        )
        if recompute and selective_checkpoint:
            # Sparse attention manages its own chunk checkpoint policy.
            return layer(*arguments, checkpoint_mlp=True, **options)
        if recompute:
            return checkpoint(
                layer,
                *arguments,
                use_reentrant=False,
                preserve_rng_state=True,
                **options,
            )
        return layer(*arguments, **options)

    def _output_logits(self, normalized, use_candidate_head, step=0):
        if use_candidate_head:
            head = (
                self.svd_candidate_head
                if self.svd_candidate_head is not None
                else self.head_for_step(step)
            )
            return head(
                normalized,
                self.lm_head.weight,
                self.candidate_top_k,
                sparse=self.sparse_candidates,
                rerank=self.candidate_rerank,
            )
        return self.lm_head(normalized)

    def _target_token_ids(self, draft_ids):
        # d2t stores OFFSETS, not absolute verifier IDs.
        return draft_ids + self.d2t[draft_ids] if self.use_draft_vocab else draft_ids

    def _training_positions(self, hidden_states, input_ids, document_ids, position_ids):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:  # noqa: PLR2004
            raise ValueError("LEAGLE forward expects one nonempty packed sequence")
        length = input_ids.shape[1]
        if hidden_states.shape != (1, length, self.fc.in_features):
            raise ValueError(
                "Target features must align with the shifted token sequence"
            )
        if document_ids.shape != input_ids.shape:
            raise ValueError("document_ids must match input_ids")
        if position_ids is None:
            indices = torch.arange(length, device=input_ids.device)
            docs = document_ids[0]
            starts = torch.where(docs != docs.roll(1), indices, 0)
            position_ids = (indices - starts.cummax(0).values + 1).unsqueeze(0)
        if position_ids.shape != input_ids.shape:
            raise ValueError("position_ids must match input_ids")
        return position_ids

    def _training_masks(
        self,
        document_ids,
        positions,
        step,
        windows,
        chunk_size,
        mask_cache=None,
        anchor_indices=None,
        checkpoint_chunks=True,
        block_offsets=None,
    ):
        length = document_ids.shape[1]
        queries = length if anchor_indices is None else anchor_indices.numel()
        return {
            window: TrajectoryAttention(
                document_ids[0],
                positions[0],
                step,
                window,
                chunk_size,
                mask_cache,
                anchor_indices,
                checkpoint_chunks=checkpoint_chunks,
                block_offsets=block_offsets,
            )
            if chunk_size
            else self._create_mask(
                trajectory_mask(
                    document_ids[0],
                    positions[0],
                    step,
                    window,
                    anchor_indices,
                    block_offsets=block_offsets,
                ),
                queries,
                length + (step + 1) * queries,
                document_ids.device,
            )
            for window in windows
        }

    def _validate_execution(
        self,
        reuse_kv,
        sparse_attention,
        candidate_addmm,
        cache_mb,
        *,
        candidate_recompute=False,
        cache_indices=False,
        candidate_train_stride=1,
    ):
        auxiliary_head = self.candidate_head is not None and not self.low_rank_main
        if not isinstance(candidate_train_stride, int) or candidate_train_stride < 1:
            raise ValueError("Candidate head train stride must be a positive integer")
        if candidate_train_stride > 1 and not auxiliary_head:
            raise ValueError(
                "Candidate head train stride requires auxiliary distillation"
            )
        if candidate_addmm and not auxiliary_head:
            raise ValueError(
                "Candidate gradient addmm requires a trained candidate head "
                "with auxiliary distillation"
            )
        if candidate_recompute and not auxiliary_head:
            raise ValueError(
                "Candidate backward recomputation requires a candidate head "
                "with auxiliary distillation"
            )
        if cache_mb is not None and cache_mb < 1:
            raise ValueError("Teacher cache budget must be positive")
        if cache_indices and cache_mb is None:
            raise ValueError("Teacher index plans require --leagle-teacher-cache")
        if reuse_kv:
            validate_kv_reuse_rope(self.rotary_emb)
        if sparse_attention and self._attn_impl != "sdpa":
            raise ValueError("LEAGLE sparse training attention requires SDPA")

    def _resolve_memory_options(
        self,
        chunk_size,
        align_candidates,
        selective_checkpoint,
        cache_masks,
        sparse_attention,
    ):
        if align_candidates:
            if self.candidate_head is None or self.low_rank_main:
                raise ValueError(
                    "Candidate chunk alignment requires a candidate head "
                    "with auxiliary distillation"
                )
            if chunk_size < 1:
                raise ValueError("LEAGLE optimization chunk sizes must be positive")
            chunk_size = max(chunk_size, self.config.candidate_head_chunk_size)
        if (selective_checkpoint or cache_masks) and not sparse_attention:
            raise ValueError(
                "Selective checkpoint and mask cache require sparse attention"
            )
        if selective_checkpoint and not self.activation_checkpointing:
            raise ValueError("Selective checkpoint requires activation checkpointing")
        return chunk_size

    def _validate_loop_hs_loss(self, enabled, weight, teacher_hidden):
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Loop HS loss weight must be finite and nonnegative")
        if enabled and (teacher_hidden is None or self.candidate_head_only):
            raise ValueError(
                "Loop HS alignment requires teacher hidden states and backbone "
                "training; candidate-head-only is unsupported"
            )

    def _training_steps(self, steps, supervised, loop_hs_loss):
        independent = self.config.independent_decoders
        trained = self.config.num_step_decoders
        if steps is None:
            steps = trained if independent else 7
        if steps < 1:
            raise ValueError("ttt_steps must be positive")
        if independent:
            if steps > trained or (supervised and steps != trained):
                raise ValueError(
                    "ttt_steps must match the trained independent decoders"
                )
            if loop_hs_loss or self.candidate_head_only:
                raise ValueError("Independent decoders require the main token loss")
        return steps

    def forward(
        self,
        hidden_states,
        input_ids,
        document_ids,
        loss_mask=None,
        position_ids=None,
        verifier_last_hidden_states=None,
        ttt_steps=None,
        ttt_step_loss_decay=1.0,
        loss_config=None,
        teacher_forcing=None,
        collect_metrics=True,
        candidate_head_train_stride=1,
        leagle_loop_hs_loss=False,
        leagle_loop_hs_loss_weight=0.1,
        leagle_reuse_training_kv=TRAINING_DEFAULTS["leagle_reuse_training_kv"],
        leagle_chunked_loss=TRAINING_DEFAULTS["leagle_chunked_loss"],
        leagle_loss_chunk_size=TRAINING_DEFAULTS["leagle_loss_chunk_size"],
        leagle_sparse_attention=TRAINING_DEFAULTS["leagle_sparse_attention"],
        leagle_attn_chunk_size=TRAINING_DEFAULTS["leagle_attn_chunk_size"],
        leagle_candidate_grad_addmm=TRAINING_DEFAULTS["leagle_candidate_grad_addmm"],
        leagle_candidate_backward_recompute=TRAINING_DEFAULTS[
            "leagle_candidate_backward_recompute"
        ],
        leagle_teacher_cache=TRAINING_DEFAULTS["leagle_teacher_cache"],
        leagle_cache_frozen_head_weights=TRAINING_DEFAULTS[
            "leagle_cache_frozen_head_weights"
        ],
        leagle_cache_teacher_indices=TRAINING_DEFAULTS["leagle_cache_teacher_indices"],
        leagle_teacher_cache_mb=TRAINING_DEFAULTS["leagle_teacher_cache_mb"],
        leagle_masked_head=TRAINING_DEFAULTS["leagle_masked_head"],
        leagle_teacher_cache_supervised=TRAINING_DEFAULTS[
            "leagle_teacher_cache_supervised"
        ],
        leagle_shared_loss_normalization=TRAINING_DEFAULTS[
            "leagle_shared_loss_normalization"
        ],
        leagle_stream_main_loss=TRAINING_DEFAULTS["leagle_stream_main_loss"],
        leagle_align_candidate_chunks=TRAINING_DEFAULTS[
            "leagle_align_candidate_chunks"
        ],
        leagle_selective_checkpoint=TRAINING_DEFAULTS["leagle_selective_checkpoint"],
        leagle_cache_attention_masks=TRAINING_DEFAULTS["leagle_cache_attention_masks"],
        leagle_attention_mask_cache_mb=TRAINING_DEFAULTS[
            "leagle_attention_mask_cache_mb"
        ],
        return_predictions=True,
        max_anchors=None,
        leagle_checkpoint_attn_chunks=TRAINING_DEFAULTS[
            "leagle_checkpoint_attn_chunks"
        ],
        leagle_checkpoint_loss_chunks=TRAINING_DEFAULTS[
            "leagle_checkpoint_loss_chunks"
        ],
        **_kwargs,
    ):
        """Run one shared TTT recurrence with optional training execution paths.

        With teacher labels, default to ground-truth-token teacher forcing.
        Without labels, return greedy autoregressive predictions only.
        A positive max_anchors caps draft trajectories and keeps the full context.
        collect_metrics=False skips diagnostics without changing the objective.
        """
        independent = self.config.independent_decoders
        ttt_steps = self._training_steps(
            ttt_steps, verifier_last_hidden_states is not None, leagle_loop_hs_loss
        )
        self._validate_loop_hs_loss(
            leagle_loop_hs_loss,
            leagle_loop_hs_loss_weight,
            verifier_last_hidden_states,
        )
        return_loss = (
            verifier_last_hidden_states is not None or self.candidate_head_only
        )
        chunked_head = (
            self.candidate_head_only
            or isinstance(verifier_last_hidden_states, SparseTeacher)
            or leagle_chunked_loss
            or leagle_teacher_cache
            or leagle_masked_head
            or leagle_shared_loss_normalization
            or leagle_stream_main_loss
            or leagle_align_candidate_chunks
        )
        leagle_loss_chunk_size = self._resolve_memory_options(
            leagle_loss_chunk_size,
            leagle_align_candidate_chunks,
            leagle_selective_checkpoint,
            leagle_cache_attention_masks,
            leagle_sparse_attention,
        )
        if leagle_teacher_cache_supervised and not leagle_teacher_cache:
            raise ValueError("Supervised teacher cache requires --leagle-teacher-cache")
        if (
            leagle_reuse_training_kv
            or chunked_head
            or leagle_sparse_attention
            or leagle_candidate_grad_addmm
            or leagle_candidate_backward_recompute
        ):
            if min(leagle_loss_chunk_size, leagle_attn_chunk_size) < 1:
                raise ValueError("LEAGLE optimization chunk sizes must be positive")
            if not return_loss:
                raise ValueError(
                    "LEAGLE training optimizations require teacher hidden states"
                )
        self._validate_execution(
            leagle_reuse_training_kv,
            leagle_sparse_attention,
            leagle_candidate_grad_addmm,
            leagle_teacher_cache_mb if leagle_teacher_cache else None,
            candidate_recompute=leagle_candidate_backward_recompute,
            cache_indices=leagle_cache_teacher_indices,
            candidate_train_stride=candidate_head_train_stride,
        )
        positions = self._training_positions(
            hidden_states, input_ids, document_ids, position_ids
        )
        anchor_indices = sample_training_anchors(
            document_ids, loss_mask, max_anchors, training=self.training
        )
        teacher_forcing = return_loss if teacher_forcing is None else teacher_forcing
        with torch.set_grad_enabled(
            torch.is_grad_enabled() and not self.candidate_head_only
        ):
            context = self.project_context(hidden_states)
        mask_cache = (
            TrajectoryMaskCache(leagle_attention_mask_cache_mb * 1024 * 1024)
            if leagle_cache_attention_masks
            else None
        )
        objective = (
            CandidateOnlyObjective(
                self,
                document_ids,
                loss_mask,
                ttt_step_loss_decay,
                collect_metrics,
                stride=candidate_head_train_stride if self.training else 1,
                grad_addmm=leagle_candidate_grad_addmm,
                backward_recompute=leagle_candidate_backward_recompute,
                need_predictions=return_predictions or not teacher_forcing,
                anchor_indices=anchor_indices,
            )
            if self.candidate_head_only
            else TrainingObjective(
                self,
                verifier_last_hidden_states,
                document_ids,
                loss_mask,
                ttt_steps,
                ttt_step_loss_decay,
                loss_config,
                collect_metrics,
                leagle_loss_chunk_size if chunked_head else 0,
                context.new_zeros(()),
                grad_addmm=leagle_candidate_grad_addmm,
                candidate_backward_recompute=leagle_candidate_backward_recompute,
                teacher_cache_mb=leagle_teacher_cache_mb if leagle_teacher_cache else 0,
                cache_frozen_head_weights=leagle_cache_frozen_head_weights,
                cache_teacher_indices=leagle_cache_teacher_indices,
                masked_head=leagle_masked_head,
                need_predictions=return_predictions or not teacher_forcing,
                cache_supervised=leagle_teacher_cache_supervised,
                shared_normalization=leagle_shared_loss_normalization,
                stream_main_loss=leagle_stream_main_loss,
                checkpoint_chunks=leagle_checkpoint_loss_chunks,
                candidate_train_stride=candidate_head_train_stride
                if self.training
                else 1,
                loop_hs_loss=leagle_loop_hs_loss,
                loop_hs_loss_weight=leagle_loop_hs_loss_weight,
                anchor_indices=anchor_indices,
            )
            if return_loss
            else None
        )
        starts = slice(None) if anchor_indices is None else anchor_indices
        state, tokens = context[:, starts], input_ids[:, starts]
        query_positions = positions[:, starts]
        teacher_tokens = (
            nn.functional.pad(input_ids, (0, ttt_steps - 1))
            if teacher_forcing
            else None
        )
        predictions = []
        caches = [None] * self.config.attention_depth
        context_cache = None
        windows = {layer.self_attn.sliding_window for layer in self.layers}
        block_size = self.config.leagle_block_size
        offsets = tuple(range(0, ttt_steps, block_size))
        for block, step in enumerate(offsets):
            if leagle_reuse_training_kv and (independent or step == 0):
                # Reuse verified KV only while the projection weights are shared.
                context_cache = [None] * len(self.layers)
            width = min(block_size, ttt_steps - step)
            frozen = (
                independent
                and not self.leagle_joint_training
                and step < self.config.num_step_decoders - 1
            )
            skip_head = (
                frozen
                and teacher_forcing
                and not (collect_metrics or return_predictions)
            )
            masks = self._training_masks(
                document_ids,
                positions,
                block,
                windows,
                leagle_attn_chunk_size if leagle_sparse_attention else 0,
                mask_cache,
                anchor_indices,
                checkpoint_chunks=leagle_checkpoint_attn_chunks,
                block_offsets=offsets if block_size > 1 else None,
            )
            with torch.set_grad_enabled(
                torch.is_grad_enabled() and not self.candidate_head_only and not frozen
            ):
                logits, state, caches, normalized = self._step(
                    tokens,
                    state,
                    self.project_context(hidden_states, step)
                    if step and self.config.independent_fusion
                    else context,
                    positions - 1,
                    query_positions + step,
                    masks,
                    caches,
                    training_context_cache=context_cache,
                    compute_logits=not chunked_head and not skip_head,
                    selective_checkpoint=leagle_selective_checkpoint,
                    low_rank_output=self.low_rank_main,
                    loop_hs_loss=objective.loop_hs
                    if leagle_loop_hs_loss and objective is not None
                    else None,
                    ttt_step=step,
                    sampled=anchor_indices is not None,
                    block_width=width,
                )
            with torch.set_grad_enabled(torch.is_grad_enabled() and not frozen):
                block_tokens = (
                    []
                    if skip_head
                    else self._read_training_block(
                        logits, normalized, objective, step, width
                    )
                )
            if return_predictions:
                predictions.extend(token.detach() for token in block_tokens)
            if step + width < ttt_steps:
                if teacher_tokens is not None:
                    # Only a completed block is visible to the next decoder call.
                    block_tokens = [
                        teacher_tokens[:, i : i + input_ids.shape[1]][:, starts]
                        for i in range(step + 1, step + width + 1)
                    ]
                tokens = (
                    block_tokens[0] if width == 1 else torch.stack(block_tokens, dim=-1)
                )
        return objective.finish(predictions) if objective is not None else predictions

    def _read_training_block(self, logits, normalized, objective, step, width):
        """Keep teacher alignment, masks, metrics and loss decay in token units."""
        scores = logits.chunk(width, dim=1) if logits is not None else (None,) * width
        tokens = []
        for i, hidden in enumerate(normalized.chunk(width, dim=1)):
            draft_ids = (
                objective.step(scores[i], hidden, step + i)
                if objective is not None
                else scores[i].argmax(-1)
            )
            if draft_ids is not None:
                tokens.append(self._target_token_ids(draft_ids))
        return tokens

    def _proposal_caches(self, length, num_tokens, prepared_context, rollout_buffers):
        if self.reuse_rollout_buffers and rollout_buffers is None:
            raise ValueError(
                "Rollout buffer reuse requires a request-local cached proposer"
            )
        if rollout_buffers is not None:
            if (
                not self.reuse_rollout_buffers
                or prepared_context is None
                or len(rollout_buffers) != self.config.attention_depth
                or any(
                    not isinstance(cache, ReusableDraftKV)
                    or isinstance(cache, InplaceStepKV) != self.inplace_step_kv
                    or cache.length != length
                    or cache.step_specific_context != self.config.independent_decoders
                    for cache in rollout_buffers
                )
            ):
                raise ValueError(
                    "Rollout buffers must match the verified prefix and logical depth"
                )
            return rollout_buffers
        return (
            [
                StaticDraftKV(
                    length + num_tokens,
                    step_specific_context=self.config.independent_decoders,
                )
                for _ in range(self.config.attention_depth)
            ]
            if self.static_kv
            else [None] * self.config.attention_depth
        )

    @staticmethod
    def _proposal_positions(hidden_states, anchor_token, position_ids, num_tokens):
        if num_tokens < 1:
            raise ValueError("num_tokens must be positive")
        if (
            hidden_states.ndim != 3  # noqa: PLR2004
            or hidden_states.shape[0] != 1
            or hidden_states.shape[1] < 1
        ):
            raise ValueError("propose requires one nonempty target prefix")
        if anchor_token.shape != (1, 1):
            raise ValueError("anchor_token must have shape [1, 1]")
        length = hidden_states.shape[1]
        if position_ids is None:
            position_ids = torch.arange(length, device=hidden_states.device).unsqueeze(
                0
            )
        if position_ids.shape != (1, length):
            raise ValueError("position_ids must match the target prefix")
        return position_ids

    def _proposal_context(self, hidden_states, prepared_context, num_tokens):
        if prepared_context is None:
            return self.project_context(hidden_states), None
        context, context_kv = prepared_context
        required = min(self.config.context_layer_count, num_tokens * len(self.layers))
        if len(context_kv) < required:
            raise ValueError("Verified KV does not cover the requested LEAGLE steps")
        return context, context_kv

    def _shared_rollout_inputs(
        self, context, context_kv, position_ids, num_tokens, block_size
    ):
        """Only the positions and verified KV are independent of sampled tokens."""
        query_positions = position_ids[:, -1:] + torch.arange(
            1,
            num_tokens + 1,
            block_size,
            device=position_ids.device,
            dtype=position_ids.dtype,
        )
        if context_kv is not None:
            # A request-local proposer already projected the new verified rows.
            return (
                context_kv,
                query_positions,
                self.rotary_emb(context, query_positions),
            )

        # Standalone propose() has no cross-round cache. Project each physical
        # layer once here, even when the same layer is visited in several loops.
        length = position_ids.shape[1]
        positions = torch.cat((position_ids, query_positions), dim=1)
        rope = self.rotary_emb(context, positions)
        prefix_rope = tuple(value[:, :length] for value in rope)
        context_kv = [
            layer.self_attn.project_context(context, prefix_rope)
            for layer in self.layers
        ]
        return context_kv, query_positions, tuple(value[:, length:] for value in rope)

    def _rollout_plans(self, position_ids, contiguous, block_size):
        """Plan constant masks once per round, leaving irregular masks per step."""
        windows = {layer.self_attn.sliding_window for layer in self.layers}
        plans = {}
        if contiguous and block_size == 1 and self.swa_window_kv:
            for window in windows:
                if window is not None or self.decode_attention:
                    plans[window] = DecodePlan(window, self.decode_attention)
        # Only the native evaluator and internally built positions are trusted.
        # An arbitrary prefix may have gaps or even contain future positions.
        if (
            None in windows
            and None not in plans
            and (
                (contiguous and (self.reduce_host_sync or self.shared_rollout))
                or (
                    self.static_kv
                    and bool((position_ids <= position_ids[:, -1:] + 1).all())
                )
            )
        ):
            plans[None] = None
        return plans, windows.difference(plans)

    @torch.no_grad()
    def propose(
        self,
        hidden_states,
        anchor_token,
        *,
        position_ids=None,
        num_tokens=None,
        temperature=0.0,
        prepared_context=None,
        rollout_buffers=None,
        return_logits=True,
        contiguous_positions=False,
        probability_buffer: DraftProbabilities | None = None,
    ):
        """Greedy or sampled proposals for one prefix, without teacher forcing.

        hidden_states: [1, context_length, auxiliary_count * hidden_size], up to
        the last verified token. anchor_token: [1, 1], the next known/bonus token.
        Returns verifier-vocabulary IDs [1, num_tokens] and draft-vocabulary
        logits [1, num_tokens, draft_vocab_size]. Draft trajectory caches are
        local to this round. An inference caller may supply prepared_context as
        (last fused target state, per-physical-layer target KV) to reuse confirmed
        context across rounds. It must cover exactly the supplied verified prefix.
        Set contiguous_positions only for a known ascending range of positions.
        Native sampled evaluation may supply request-local probability storage.
        In that case scores are the exact FP32 distribution used for sampling,
        valid until the next proposal writes the same buffer.
        """
        validate_temperature(temperature)
        if not return_logits and temperature > 0:
            raise ValueError("Sampled proposals must retain logits for verification")
        if self.training:
            raise ValueError("Call model.eval() before proposing tokens")
        if num_tokens is None:
            num_tokens = (
                self.config.num_step_decoders if self.config.independent_decoders else 7
            )
        if (
            self.config.independent_decoders
            and num_tokens > self.config.num_step_decoders
        ):
            raise ValueError("num_tokens exceeds the trained independent decoders")
        contiguous_positions = contiguous_positions or position_ids is None
        position_ids = self._proposal_positions(
            hidden_states, anchor_token, position_ids, num_tokens
        )
        length = hidden_states.shape[1]
        context, context_kv = self._proposal_context(
            hidden_states, prepared_context, num_tokens
        )
        state = context[:, -1:]
        caches = self._proposal_caches(
            length, num_tokens, prepared_context, rollout_buffers
        )
        tokens = anchor_token
        proposals, all_logits = [], []
        block_size = self._inference_block_size or self.config.leagle_block_size
        masks, dynamic_windows = self._rollout_plans(
            position_ids, contiguous_positions, block_size
        )
        offsets = tuple(range(0, num_tokens, block_size))
        if self.shared_rollout:
            context_kv, positions, rope = self._shared_rollout_inputs(
                context, context_kv, position_ids, num_tokens, block_size
            )
        for block, step in enumerate(offsets):
            width = min(block_size, num_tokens - step)
            if self.shared_rollout:
                query_positions = positions[:, block : block + 1]
                embeddings = tuple(value[:, block : block + 1] for value in rope)
            else:
                query_positions = position_ids[:, -1:] + 1 + step
                embeddings = None
            for window in dynamic_windows:
                masks[window] = self._create_mask(
                    rollout_mask(
                        position_ids[0],
                        query_positions[0, 0],
                        block,
                        window,
                        block_offsets=offsets if block_size > 1 else None,
                    ),
                    1,
                    length + block + 1,
                    hidden_states.device,
                )
            logits, state, caches, _ = self._step(
                tokens,
                state,
                self.project_context(hidden_states, step)
                if step and self.config.independent_fusion and context_kv is None
                else context,
                position_ids,
                query_positions,
                masks,
                caches,
                context_kv=context_kv,
                use_candidate_head=self.candidate_head_enabled,
                ttt_step=step,
                block_width=width,
                position_embeddings=embeddings,
                fuse_output_norm=(
                    self.fused_add_rms_norm
                    and self.config.loop_mode == "full"
                    and width == 1
                ),
            )
            tokens, logits = self._sample_proposal(
                logits, temperature, probability_buffer, step
            )
            proposals.append(tokens)
            tokens = tokens.unsqueeze(1) if width > 1 else tokens
            if return_logits and probability_buffer is None:
                all_logits.append(logits)
        scores = self._proposal_scores(all_logits, probability_buffer, num_tokens)
        return torch.cat(proposals, dim=1), scores

    @staticmethod
    def _proposal_scores(all_logits, probability_buffer, num_tokens):
        if probability_buffer is not None:
            return probability_buffer.prefix(num_tokens)
        if not all_logits:
            return None
        if isinstance(all_logits[0], SparseCandidateLogits):
            return SparseCandidateLogits.concatenate(all_logits)
        return torch.cat(all_logits, dim=1)

    def _sample_proposal(self, logits, temperature, probability_buffer=None, step=0):
        if probability_buffer is not None:
            tokens = probability_buffer.sample(
                logits, temperature, step, self._target_token_ids
            )
            return tokens, None
        if isinstance(logits, SparseCandidateLogits):
            tokens = self._target_token_ids(
                logits.sample(temperature, fast_temp_one=self.fast_temp_one)
            )
            logits = SparseCandidateLogits(
                self._target_token_ids(logits.indices),
                logits.values,
                self.config.target_vocab_size,
            )
            return tokens, logits
        sampled = (
            sample_from_logits(logits, temperature, fast_temp_one=True)
            if self.fast_temp_one
            else sample_from_logits(logits, temperature)
        )
        return self._target_token_ids(sampled), logits

    @classmethod
    def from_training_args(cls, verifier_config, t2d=None, d2t=None, **kwargs):
        independent = kwargs.get("independent_decoders", False)
        steps = kwargs.get("ttt_steps", 1 if independent else 7)
        if independent and steps != 1:
            raise ValueError("Start independent decoders at --ttt-steps 1")
        target_layers = resolve_target_layer_ids(
            kwargs.get("target_layer_ids"),
            kwargs["verifier_name_or_path"],
            trust_remote_code=kwargs.get("trust_remote_code", False),
        )
        verifier_config._attn_implementation = kwargs.get(  # noqa: SLF001
            "draft_attn_impl", "simple_flex_attention"
        )
        candidate_head = kwargs.get("candidate_head", True)
        rerank = kwargs.get("candidate_rerank", not candidate_head)
        rank = kwargs.get("candidate_head_rank")
        top_k = kwargs.get("candidate_head_top_k", 128)
        if candidate_head and not rerank:
            if rank is None:
                rank = max(1, verifier_config.hidden_size // 8)
            # The main head scores the full vocabulary. Keep the unused retrieval
            # setting valid even for small draft vocabularies.
            top_k = min(top_k, kwargs["draft_vocab_size"])
            logger.info(
                "LEAGLE SlimSpec main head: hidden_size=%d, rank=%d",
                verifier_config.hidden_size,
                rank,
            )
        config = LEagleSpeculatorConfig(
            transformer_layer_config=verifier_config,
            draft_vocab_size=kwargs["draft_vocab_size"],
            aux_hidden_state_layer_ids=target_layers,
            num_loops=kwargs.get("num_loops", 1),
            loop_mode=kwargs.get("loop_mode", "full"),
            norm_output=kwargs.get("norm_output", True),
            leagle_block_size=kwargs.get("leagle_block_size", 1),
            independent_decoders=independent,
            independent_fusion=kwargs.get("independent_fusion", False),
            independent_heads=kwargs.get("independent_heads", False),
            candidate_head=candidate_head,
            candidate_rerank=rerank,
            candidate_head_rank=rank if rank is not None else 256,
            candidate_head_top_k=top_k,
            candidate_head_loss_weight=kwargs.get("candidate_head_loss_weight", 1.0),
            candidate_head_chunk_size=kwargs.get("candidate_head_chunk_size", 32),
            speculators_config=SpeculatorsConfig.greedy_for_verifier(
                algorithm="leagle",
                speculative_tokens=steps,
                verifier_name_or_path=kwargs["verifier_name_or_path"],
            ),
        )
        model = cls(config)
        model.load_vocab_mappings(t2d, d2t)
        model.load_verifier_weights()
        return model

    @staticmethod
    def get_trainer_kwargs(**kwargs):
        kwargs.update(resolve_optimization_groups(kwargs))
        if (
            str(kwargs.get("hidden_states_dtype", "bfloat16")).removeprefix("torch.")
            != "float32"
        ):
            for flag, label in (
                ("leagle_stream_main_loss", "streaming main loss"),
                ("leagle_shared_loss_normalization", "shared loss normalization"),
            ):
                if kwargs.get(flag, False):
                    logger.warning(
                        "LEAGLE %s is FP32-only. Low-precision heads use the "
                        "reference loss chunks to preserve loss scaling "
                        "and native loss precision.",
                        label,
                    )
        call_kwargs = {
            "max_anchors": kwargs.get("max_anchors", 0),
            "ttt_steps": kwargs.get(
                "ttt_steps", 1 if kwargs.get("independent_decoders") else 7
            ),
            "ttt_step_loss_decay": kwargs.get("ttt_step_loss_decay", 1.0),
            "loss_config": resolve_training_loss(**kwargs),
            "teacher_forcing": True,
            "collect_metrics": True,
            "candidate_head_train_stride": kwargs.get("candidate_head_train_stride", 1),
            "leagle_loop_hs_loss": kwargs.get("leagle_loop_hs_loss", False),
            "leagle_loop_hs_loss_weight": kwargs.get("leagle_loop_hs_loss_weight", 0.1),
            # Predictions are unused by the trainer, even on metric steps.
            "return_predictions": False,
            **{
                name: kwargs.get(name, default)
                for name, default in TRAINING_DEFAULTS.items()
            },
        }
        if call_kwargs["leagle_candidate_backward_recompute"]:
            logger.info(
                "Candidate backward recomputation enabled: extra teacher/candidate "
                "projections, native loss scaling and FP32 step accumulation. "
                "Candidate addmm and masked-row compaction are overridden."
            )
        if (
            kwargs.get("candidate_head", False)
            and kwargs.get("candidate_rerank", True)
            and not call_kwargs["leagle_candidate_backward_recompute"]
            and not call_kwargs["leagle_align_candidate_chunks"]
            and any(
                call_kwargs[name]
                for name in (
                    "leagle_chunked_loss",
                    "leagle_teacher_cache",
                    "leagle_masked_head",
                    "leagle_shared_loss_normalization",
                    "leagle_stream_main_loss",
                )
            )
            and kwargs.get("candidate_head_chunk_size", 32)
            > call_kwargs["leagle_loss_chunk_size"]
        ):
            logger.warning(
                "Candidate chunks are capped by leagle_loss_chunk_size=%s. "
                "Use --leagle-align-candidate-chunks to enlarge the main chunks; "
                "this increases temporary device memory.",
                call_kwargs["leagle_loss_chunk_size"],
            )
        if call_kwargs["candidate_head_train_stride"] > 1:
            if not kwargs.get("candidate_head", False) or not kwargs.get(
                "candidate_rerank", True
            ):
                raise ValueError(
                    "Candidate head train stride requires auxiliary distillation"
                )
            logger.info(
                "Candidate KL training uses every %d-th eligible position, "
                "rotating across TTT steps. Main loss and validation use all "
                "eligible positions on the selected trajectories.",
                call_kwargs["candidate_head_train_stride"],
            )
        return call_kwargs, {**call_kwargs, "candidate_head_train_stride": 1}
