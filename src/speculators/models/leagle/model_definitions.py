"""KV-conditioned decoder with explicit, immutable draft-cache inputs.

Only token steps append cache entries. A caller owns one cache per logical
attention visit, even though loops share weights. FFN loops do not add KV caches.
"""

import torch
from torch import nn
from torch.nn import functional
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3.modeling_qwen3 import (
    ALL_ATTENTION_FUNCTIONS,
    Qwen3MLP,
    Qwen3RMSNorm,
    eager_attention_forward,
)

from speculators.models.dflash.model_definitions import (
    Qwen3DFlashAttention,
    _rotate_half,
    apply_rotary_pos_emb,
)
from speculators.models.leagle.attention import DecodePlan
from speculators.models.leagle.cache import StaticDraftKV
from speculators.models.leagle.fused_norm import add_rms_norm
from speculators.models.leagle.sparse_attention import (
    TrajectoryAttention,
    trajectory_attention,
)

DraftKV = tuple[torch.Tensor, torch.Tensor]


def _packed_rows(*parameters):
    """Keep separate checkpoint parameters in adjacent, non-overlapping slices."""
    first = parameters[0]
    address = first.untyped_storage().data_ptr()
    offset = first.storage_offset()
    rows = 0
    # A dtype/device move or assign=True load can replace individual storages.
    for param in parameters:
        if (
            param.storage_offset() != offset
            or param.untyped_storage().data_ptr() != address
            or not param.is_contiguous()
        ):
            packed = torch.cat(parameters)
            slices = packed.split([p.shape[0] for p in parameters])
            for part, view in zip(parameters, slices, strict=True):
                part.set_(view)
            return packed
        offset += param.numel()
        rows += param.shape[0]
    return first.as_strided((rows, *first.shape[1:]), first.stride())


class LEagleAttention(Qwen3DFlashAttention):
    fused_qkv = False
    fused_qk_rope = False

    def packed_qkv(self):
        q, k, v = self.q_proj, self.k_proj, self.v_proj
        weight = _packed_rows(q.weight, k.weight, v.weight)
        bias = _packed_rows(q.bias, k.bias, v.bias) if q.bias is not None else None
        return weight, bias

    def project_context(self, target_hidden, position_embeddings) -> DraftKV:
        """Project a verified context suffix once for inference cache reuse."""
        batch, length = target_hidden.shape[:2]
        fused = self.fused_qkv and not self.training and not torch.is_grad_enabled()
        if fused:
            # Take the adjacent K/V rows directly. Verified states need no Q.
            weight, bias = self.packed_qkv()
            start = self.q_proj.out_features
            kv = functional.linear(
                target_hidden, weight[start:], None if bias is None else bias[start:]
            )
            key, value = kv.chunk(2, dim=-1)
        else:
            key, value = self.k_proj(target_hidden), self.v_proj(target_hidden)
        shape = (batch, length, -1, self.head_dim)
        key = self.k_norm(key.view(shape)).transpose(1, 2)
        if fused:
            cos, sin = position_embeddings
            key = key * cos.unsqueeze(1) + _rotate_half(key) * sin.unsqueeze(1)
        else:
            _, key = apply_rotary_pos_emb(key, key, *position_embeddings)
        return key, value.view(shape).transpose(1, 2)

    def _project_draft(self, hidden_states, position_embeddings, return_context_kv):
        """Project draft tokens when the verified context is already cached."""
        batch, length = hidden_states.shape[:2]
        shape = (batch, length, -1, self.head_dim)
        cos, sin = (value[:, -length:] for value in position_embeddings)
        if not return_context_kv and (self.training or torch.is_grad_enabled()):
            raise ValueError("Precomputed LEAGLE context KV is inference-only")
        if self.fused_qkv and not return_context_kv:
            qkv = functional.linear(hidden_states, *self.packed_qkv())
            q_size, k_size = self.q_proj.out_features, self.k_proj.out_features
            if self.fused_qk_rope and batch == length == 1:
                # Triton is optional, even when other rollout optimizations run.
                from .fused_qk_rope import fused_qk_rope  # noqa: PLC0415

                qk, value = qkv.split((q_size + k_size, k_size), dim=-1)
                query, key = fused_qk_rope(
                    qk.view(-1, self.head_dim),
                    q_size // self.head_dim,
                    self.q_norm,
                    self.k_norm,
                    cos,
                    sin,
                )
                return query, key, value.view(shape).transpose(1, 2)
            query, key, value = qkv.split((q_size, k_size, k_size), dim=-1)
        else:
            query = self.q_proj(hidden_states)
            key = self.k_proj(hidden_states)
            value = self.v_proj(hidden_states)
        query = self.q_norm(query.view(shape)).transpose(1, 2)
        key = self.k_norm(key.view(shape)).transpose(1, 2)
        query, key = apply_rotary_pos_emb(query, key, cos, sin)
        return query, key, value.view(shape).transpose(1, 2)

    def forward(
        self,
        hidden_states,
        target_hidden,
        position_embeddings,
        attention_mask,
        past_draft_kv: DraftKV | StaticDraftKV | None = None,
        context_kv: DraftKV | None = None,
        return_context_kv: bool = False,
    ):
        batch, query_length = hidden_states.shape[:2]
        context_length = target_hidden.shape[1]
        shape = (batch, query_length, -1, self.head_dim)
        if context_kv is None:
            query = self.q_norm(self.q_proj(hidden_states).view(shape)).transpose(1, 2)
            key = torch.cat(
                [self.k_proj(target_hidden), self.k_proj(hidden_states)], dim=1
            ).view(batch, context_length + query_length, -1, self.head_dim)
            key = self.k_norm(key).transpose(1, 2)
            query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
            context_key, draft_key = key.split([context_length, query_length], dim=-2)
            context_value = (
                self.v_proj(target_hidden)
                .view(batch, context_length, -1, self.head_dim)
                .transpose(1, 2)
            )
            draft_value = self.v_proj(hidden_states).view(shape).transpose(1, 2)
        else:
            context_key, context_value = context_kv
            query, draft_key, draft_value = self._project_draft(
                hidden_states, position_embeddings, return_context_kv
            )
        if past_draft_kv is not None and not isinstance(past_draft_kv, StaticDraftKV):
            draft_key = torch.cat([past_draft_kv[0], draft_key], dim=-2)
            draft_value = torch.cat([past_draft_kv[1], draft_value], dim=-2)
        output, present = self._attend(
            query,
            context_key,
            context_value,
            draft_key,
            draft_value,
            attention_mask,
            past_draft_kv,
        )
        output = self.o_proj(output.reshape(batch, query_length, -1))
        result = (output, present)
        return (*result, (context_key, context_value)) if return_context_kv else result

    def _attend(
        self, query, context_key, context_value, draft_key, draft_value, mask, cache
    ):
        if isinstance(mask, TrajectoryAttention):
            output = trajectory_attention(
                self, mask, query, context_key, context_value, draft_key, draft_value
            )
            return output, (draft_key, draft_value)
        plan = mask if isinstance(mask, DecodePlan) else None
        window = plan.window if plan is not None else None
        if isinstance(cache, StaticDraftKV):
            key, value = cache.append_draft(
                context_key, context_value, draft_key, draft_value
            )
            present = cache
            if window is not None:
                # Keep the cache's logical length intact for rollback. Only the
                # attention operator needs the last W entries, including self.
                key, value = key[..., -window:, :], value[..., -window:, :]
        else:
            # The immutable target prefix is never appended to the draft cache.
            key = _join_visible(context_key, draft_key, window)
            value = _join_visible(context_value, draft_value, window)
            present = (draft_key, draft_value)
        if plan is not None:
            mask = None
            if plan.use_kernel:
                from .decode_attention import decode_attention  # noqa: PLC0415

                output = decode_attention(query, key, value, self.scaling)
                if output is not None:
                    return output, present
        implementation = self.config._attn_implementation  # noqa: SLF001
        attention = (
            eager_attention_forward
            if implementation == "eager"
            else ALL_ATTENTION_FUNCTIONS[implementation]
        )
        output, _ = attention(
            self,
            query,
            key,
            value,
            mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
        )
        return output, present


def _join_visible(context, draft, window):
    """Slice before concatenation to avoid copying an invisible prefix."""
    if window is not None:
        prefix = window - draft.shape[-2]
        if prefix <= 0:
            return draft[..., -window:, :]
        context = context[..., -prefix:, :]
    return torch.cat([context, draft], dim=-2)


class LEagleDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = LEagleAttention(config, layer_idx)
        self.mlp = Qwen3MLP(config)
        self.fused_ffn = False
        self.fused_add_rms_norm = False
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        target_hidden,
        hidden_states,
        position_embeddings,
        attention_mask,
        past_draft_kv=None,
        context_kv=None,
        return_context_kv=False,
        checkpoint_mlp=False,
        *,
        loop_mode="full",
        num_loops=1,
        return_loop_hidden=False,
        output_norm=None,
    ):
        if loop_mode != "full":
            return self._sublayer_forward(
                target_hidden,
                hidden_states,
                position_embeddings,
                attention_mask,
                past_draft_kv,
                context_kv,
                return_context_kv,
                checkpoint_mlp,
                loop_mode,
                num_loops,
                return_loop_hidden,
            )
        result = self.self_attn(
            self.input_layernorm(hidden_states),
            target_hidden,
            position_embeddings,
            attention_mask,
            past_draft_kv,
            context_kv,
            return_context_kv,
        )
        attention, present = result[:2]
        hidden_states, normalized = self._finish_attention(
            hidden_states, attention, checkpoint_mlp, output_norm
        )
        if output_norm is not None:
            return hidden_states, present, *result[2:], normalized
        return hidden_states, present, *result[2:]

    def _finish_attention(self, hidden, attention, checkpoint_mlp, output_norm=None):
        if (
            self.fused_add_rms_norm
            and not self.training
            and not torch.is_grad_enabled()
        ):
            residual, normalized = add_rms_norm(
                hidden, attention, self.post_attention_layernorm
            )
            update = self._normalized_mlp(normalized)
            if output_norm is not None:
                # Keep raw and normalized states for both feedback policies.
                return add_rms_norm(residual, update, output_norm)
            return residual + update, None
        hidden = self._residual_mlp(hidden + attention, checkpoint_mlp)
        return hidden, output_norm(hidden) if output_norm is not None else None

    def _residual_mlp(self, hidden_states, checkpoint_mlp):
        mlp_output = (
            checkpoint(
                self._mlp_forward,
                hidden_states,
                use_reentrant=False,
                preserve_rng_state=True,
            )
            if checkpoint_mlp and torch.is_grad_enabled()
            else self._mlp_forward(hidden_states)
        )
        return hidden_states + mlp_output

    def _sublayer_forward(
        self,
        target_hidden,
        hidden_states,
        position_embeddings,
        attention_mask,
        past_draft_kv,
        context_kv,
        return_context_kv,
        checkpoint_mlp,
        loop_mode,
        num_loops,
        return_loop_hidden,
    ):
        """A^R F or A F^R, returning intermediate states without side effects.

        Loop supervision is attached by the caller outside layer checkpointing;
        recomputing this function must never accumulate an auxiliary loss twice.
        The enclosing layer call also preserves FSDP's parameter-gather boundary.
        """
        attention_loops = num_loops if loop_mode == "attn" else 1
        ffn_loops = num_loops if loop_mode == "ffn" else 1
        if len(past_draft_kv) != attention_loops:
            raise ValueError("Sublayer loop needs one draft cache per attention visit")
        presents, intermediate = [], []
        for repeat in range(attention_loops):
            result = self.self_attn(
                self.input_layernorm(hidden_states),
                target_hidden,
                position_embeddings,
                attention_mask,
                past_draft_kv[repeat],
                context_kv,
                return_context_kv,
            )
            attention, present = result[:2]
            presents.append(present)
            if return_context_kv:
                context_kv = result[2]
            if repeat + 1 < attention_loops:
                hidden_states = hidden_states + attention
                if return_loop_hidden:
                    intermediate.append(hidden_states)
        # Only the final attention update flows directly into the first FFN.
        hidden_states, _ = self._finish_attention(
            hidden_states, attention, checkpoint_mlp
        )
        for _ in range(1, ffn_loops):
            if return_loop_hidden:
                intermediate.append(hidden_states)
            hidden_states = self._residual_mlp(hidden_states, checkpoint_mlp)
        context_result = (context_kv,) if return_context_kv else ()
        return hidden_states, presents, *context_result, tuple(intermediate)

    @torch.no_grad()
    def set_fused_qkv(self, enabled):
        self.self_attn.fused_qkv = enabled
        if enabled and not self.training:
            self.self_attn.packed_qkv()

    def set_fused_add_rms_norm(self, enabled):
        self.fused_add_rms_norm = enabled

    @torch.no_grad()
    def set_fused_ffn(self, enabled):
        """Pack at eval setup so the first proposal does not pay for the copy."""
        self.fused_ffn = enabled
        if enabled and not self.training:
            self._gate_up_weight()

    def _gate_up_weight(self):
        return _packed_rows(self.mlp.gate_proj.weight, self.mlp.up_proj.weight)

    def _mlp_forward(self, hidden_states):
        return self._normalized_mlp(self.post_attention_layernorm(hidden_states))

    def _normalized_mlp(self, normalized):
        if not self.fused_ffn or self.training or torch.is_grad_enabled():
            return self.mlp(normalized)
        gate_up = functional.linear(normalized, self._gate_up_weight())
        if (
            gate_up.device.type == "npu"
            and self.mlp.config.hidden_act == "silu"
            and gate_up.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and gate_up.numel()
            and gate_up.is_contiguous()
        ):
            swiglu = getattr(torch.ops.npu, "npu_swiglu", None)
            if swiglu is not None:
                try:
                    activated = swiglu(gate_up, dim=-1)
                except NotImplementedError:
                    pass  # Some builds expose the op without a matching kernel.
                else:
                    return self.mlp.down_proj(activated)
        gate, up = gate_up.chunk(2, dim=-1)
        return self.mlp.down_proj(self.mlp.act_fn(gate) * up)
