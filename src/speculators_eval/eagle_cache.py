"""Request-local LEAGLE prefix caches; synthetic draft states never survive a round."""

import torch

from speculators.models.leagle import LEagleDraftModel
from speculators.models.leagle.cache import (
    InplaceStepKV,
    ReusableDraftKV,
    SharedRolloutKV,
    SlidingRolloutKV,
    SlidingWindowKV,
    StaticKVBuffer,
)
from speculators.models.utils import validate_kv_reuse_rope


def _validate_rope(draft):
    validate_kv_reuse_rope(
        draft.rotary_emb, hint="use --no-draft-kv-reuse for this checkpoint"
    )


class LEagleCachedProposer:
    """Reuse real target context projections, independently of per-loop draft KV."""

    def __init__(self, draft, *, capacity=None, max_draft_tokens=None):
        _validate_rope(draft)
        self.draft = draft
        self.length = 0
        self.context_kv = []
        self._ring_budget = None
        self._prefix_limit = None
        self.layers = tuple(draft.iter_context_layers())
        if max_draft_tokens is not None:
            # The request may use only a prefix of the trained decoder chain.
            self.layers = self.layers[: max_draft_tokens * len(draft.layers)]
        self.buffers = (
            [StaticKVBuffer(capacity) for _ in self.layers]
            if draft.static_kv and capacity is not None
            else None
        )
        if draft.static_kv and self.buffers is None:
            raise ValueError(
                "Static verified-prefix KV requires an explicit request capacity"
            )
        self.rollout_buffers = None
        if draft.inplace_step_kv:
            # Prefix buffers are step-major. Logical visits to the same layer
            # borrow the same storage but keep distinct synthetic histories.
            self.rollout_buffers = [
                InplaceStepKV(self.buffers[index :: len(draft.layers)])
                for index in draft.config.attention_layer_indices
            ]
        elif (
            draft.reuse_rollout_buffers
            and draft.shared_rollout
            and not draft.config.independent_decoders
            and draft.config.attention_depth == len(draft.layers)
        ):
            # Repeated attention visits need separate suffixes. A single visit
            # per layer (including FFN-only loops) can use its prefix's tail.
            self.rollout_buffers = [SharedRolloutKV(slot) for slot in self.buffers]
            if draft.swa_ring_kv:
                # The caller supplies the position contract at proposal time.
                self._ring_budget = max_draft_tokens or 0
        elif draft.reuse_rollout_buffers:
            self.rollout_buffers = [
                ReusableDraftKV(
                    capacity, step_specific_context=draft.config.independent_decoders
                )
                for _ in range(draft.config.attention_depth)
            ]

    def _configure_ring(self, contiguous_positions, num_tokens):
        draft = self.draft
        width = draft._inference_block_size or draft.config.leagle_block_size  # noqa: SLF001
        eligible = contiguous_positions and width == 1
        if self.length and eligible and num_tokens <= self._ring_budget:
            return
        # A direct caller can change its budget or lose the contiguous-position
        # guarantee. Rebuild from the supplied real features in either case.
        capacity = self.buffers[0].capacity
        budget = max(self._ring_budget, num_tokens)
        self.length = 0
        self.context_kv = []
        self._ring_budget = self._prefix_limit = None
        self.buffers, self.rollout_buffers = [], []
        windows = []
        for layer in self.layers:
            window = layer.self_attn.sliding_window
            if eligible and window and 2 * window + budget < capacity:
                slot = SlidingWindowKV(capacity, window, budget)
                rollout = SlidingRolloutKV(slot)
                windows.append(window)
                self._ring_budget = budget
            else:
                slot = StaticKVBuffer(capacity)
                rollout = SharedRolloutKV(slot)
            self.buffers.append(slot)
            self.rollout_buffers.append(rollout)
        if len(windows) == len(self.layers):
            self._prefix_limit = max(windows)

    @torch.inference_mode()
    def __call__(
        self,
        draft,
        *,
        hidden_states,
        input_ids,
        position_ids,
        num_tokens,
        temperature=0.0,
        return_logits=True,
        contiguous_positions=False,
        probability_buffer=None,
    ):
        length = hidden_states.shape[1]
        if draft is not self.draft or draft.training:
            raise ValueError("LEAGLE cache belongs to one eval-mode draft and request")
        if length <= self.length:
            raise ValueError(
                "LEAGLE cached proposals require a growing verified prefix"
            )
        if input_ids.shape != (1, length + 1) or position_ids.shape != (1, length):
            raise ValueError(
                "Expected verified prefix features and tokens plus one anchor"
            )
        if self._ring_budget is not None:
            self._configure_ring(contiguous_positions, num_tokens)
        # Only newly VERIFIED target features enter this cache. The preceding
        # round's predicted states are never valid substitutes, even on acceptance.
        start = self.length
        if self._prefix_limit is not None:
            start = max(start, length - self._prefix_limit)
        verified = hidden_states[:, start:]
        suffix = draft.project_context(verified)
        initial_state = suffix[:, -1:]
        rope = draft.rotary_emb(suffix, position_ids[:, start:])
        self._append_verified(verified, suffix, rope, length)
        return draft.propose(
            hidden_states,
            input_ids[:, -1:],
            position_ids=position_ids,
            num_tokens=num_tokens,
            temperature=temperature,
            return_logits=return_logits,
            contiguous_positions=contiguous_positions,
            prepared_context=(initial_state, self.context_kv),
            rollout_buffers=self.rollout_buffers,
            probability_buffer=probability_buffer,
        )

    def _append_verified(self, verified, suffix, rope, length):
        draft = self.draft
        layers_per_step = len(draft.layers)
        updated = []
        for index, layer in enumerate(self.layers):
            # A step's layers share its fused target features. RoPE depends on
            # the verified positions and can be reused across all steps.
            if (
                draft.config.independent_fusion
                and index
                and index % layers_per_step == 0
            ):
                suffix = draft.project_context(verified, step=index // layers_per_step)
            key, value = layer.self_attn.project_context(suffix, rope)
            if self.buffers is not None:
                slot = self.buffers[index]
                if isinstance(slot, SlidingWindowKV):
                    key, value = slot.append(key, value, verified_length=length)
                else:
                    key, value = slot.append(key, value)
            elif self.context_kv:
                old_key, old_value = self.context_kv[index]
                key = torch.cat([old_key, key], dim=-2)
                value = torch.cat([old_value, value], dim=-2)
            updated.append((key, value))
        self.context_kv = updated
        self.length = length
        if self.rollout_buffers is not None:
            for index, buffer in zip(
                draft.config.attention_layer_indices, self.rollout_buffers, strict=True
            ):
                buffer.begin_round(*self.context_kv[index])


def cached_proposal(draft, propose, *, capacity=None, max_draft_tokens=None):
    """Create one cache per generation; custom proposal callbacks are unchanged."""
    if propose is None and isinstance(draft, LEagleDraftModel):
        return LEagleCachedProposer(
            draft, capacity=capacity, max_draft_tokens=max_draft_tokens
        )
    return propose
