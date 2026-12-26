"""Opt-in, request-local inference buffers; never used by autograd."""

import torch


class StaticKVBuffer:
    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("Static KV capacity must be positive")
        self.capacity = capacity
        self.length = 0
        self.key = self.value = None

    def append(self, key, value):
        if torch.is_grad_enabled():
            raise ValueError("Static KV buffers are inference-only")
        end = self.length + key.shape[-2]
        if key.shape != value.shape or end > self.capacity:
            raise ValueError("Static KV shape mismatch or capacity exceeded")
        if self.key is None:
            shape = (*key.shape[:-2], self.capacity, key.shape[-1])
            self.key = key.new_empty(shape)
            self.value = value.new_empty(shape)
        for source, storage in ((key, self.key), (value, self.value)):
            if (
                source.shape[:-2] != storage.shape[:-2]
                or source.shape[-1] != storage.shape[-1]
                or source.dtype != storage.dtype
                or source.device != storage.device
            ):
                raise ValueError("Static KV cannot change shape, device or dtype")
            storage[..., self.length : end, :].copy_(source)
        self.length = end
        return self.key[..., :end, :], self.value[..., :end, :]


class StaticDraftKV(StaticKVBuffer):
    """One token trajectory at one logical depth, discarded after each round."""

    def __init__(self, capacity, *, step_specific_context=False):
        super().__init__(capacity)
        self.step_specific_context = step_specific_context

    def append_draft(self, context_key, context_value, key, value):
        if self.length == 0:
            self.append(context_key, context_value)
        elif self.step_specific_context:
            # Each decoder projects the verified prefix with its own K/V.
            # Keep the synthetic suffix exactly as produced by earlier steps.
            end = self.length
            self.length = 0
            self.append(context_key, context_value)
            self.length = end
        return self.append(key, value)


class ReusableDraftKV(StaticDraftKV):
    """Request-local storage; replace every synthetic suffix before a new round."""

    def __init__(self, capacity, *, step_specific_context=False):
        super().__init__(capacity, step_specific_context=step_specific_context)
        self.verified_length = 0

    def _prefix_length(self, context_key, context_value):
        if torch.is_grad_enabled():
            raise ValueError("Reusable draft KV is inference-only")
        length = context_key.shape[-2]
        if length < self.verified_length or context_key.shape != context_value.shape:
            raise ValueError("Reusable draft KV requires a growing verified prefix")
        return length

    def begin_round(self, context_key, context_value):
        length = self._prefix_length(context_key, context_value)
        # Drop accepted AND rejected synthetic states. Both must be replaced by
        # the target-conditioned projections, never promoted to verified context.
        self.length = self.verified_length
        self.append(
            context_key[..., self.verified_length : length, :],
            context_value[..., self.verified_length : length, :],
        )
        self.verified_length = length


class SharedRolloutKV(ReusableDraftKV):
    """Borrow a shared decoder's prefix storage for a single attention visit."""

    def __init__(self, prefix: StaticKVBuffer):
        super().__init__(prefix.capacity)
        self.prefix = prefix

    def begin_round(self, context_key, context_value):
        length = self._prefix_length(context_key, context_value)
        if (
            not length
            or length != self.prefix.length
            or context_key.data_ptr() != self.prefix.key.data_ptr()
            or context_value.data_ptr() != self.prefix.value.data_ptr()
        ):
            raise ValueError("Shared rollout KV requires its own verified prefix")
        # append_draft advances only this cursor. Next round, the prefix owner
        # writes real projections over the synthetic suffix, even on acceptance.
        self.key, self.value = self.prefix.key, self.prefix.value
        self.length = self.verified_length = length


class SlidingWindowKV(StaticKVBuffer):
    """Mirror verified rows so any window fits in one ordered tensor view.

    The first W rows are authoritative. The mirror serves wrapped reads and
    its unused suffix can hold speculative rows. The request cursor remains
    absolute for RoPE and rollback, regardless of the number of retained rows.
    """

    def __init__(self, capacity, window, max_draft_tokens):
        super().__init__(capacity)
        if window < 1 or max_draft_tokens < 1:
            raise ValueError("Sliding KV needs a positive window and draft budget")
        self.window = window
        self.max_draft_tokens = max_draft_tokens
        self.start = 0
        self.rows = (None, None)

    def owns(self, key, value):
        return self.length and key is self.rows[0] and value is self.rows[1]

    def _store(self, rows, storage, offset):
        if (
            rows.shape[:-2] != storage.shape[:-2]
            or rows.shape[-1] != storage.shape[-1]
            or rows.dtype != storage.dtype
            or rows.device != storage.device
        ):
            raise ValueError("Sliding KV cannot change shape, device or dtype")
        count = rows.shape[-2]
        first = min(count, self.window - offset)
        # A wrap already writes the second copy of the leading rows.
        storage[..., offset : offset + count, :].copy_(rows)
        mirror = self.window + offset
        storage[..., mirror : mirror + first, :].copy_(rows[..., :first, :])
        if first < count:
            storage[..., : count - first, :].copy_(rows[..., first:, :])

    def append(self, key, value, *, verified_length=None):
        if torch.is_grad_enabled():
            raise ValueError("Sliding KV is inference-only")
        count = key.shape[-2]
        end = self.length + count if verified_length is None else verified_length
        if (
            key.shape != value.shape
            or not self.length < end <= self.capacity
            or not min(self.window, end - self.length) <= count <= end - self.length
        ):
            raise ValueError(
                "Sliding KV needs the new verified suffix up to its window"
            )
        if self.key is None:
            # Sequence-major storage allows direct BSND reads of any slice.
            batch, heads, _, dim = key.shape
            shape = (batch, 2 * self.window + self.max_draft_tokens, heads, dim)
            self.key = key.new_empty(shape).transpose(1, 2)
            self.value = value.new_empty(shape).transpose(1, 2)
        count = min(count, self.window)
        offset = (end - count) % self.window
        self._store(key[..., -count:, :], self.key, offset)
        self._store(value[..., -count:, :], self.value, offset)
        self.length = end
        self.start = max(end - self.window, 0) % self.window
        span = slice(self.start, self.start + min(end, self.window))
        self.rows = self.key[..., span, :], self.value[..., span, :]
        return self.rows


class SlidingRolloutKV(ReusableDraftKV):
    """Append once after the live verified view, leaving its cursor untouched."""

    def __init__(self, prefix: SlidingWindowKV):
        super().__init__(prefix.capacity)
        self.prefix = prefix

    def begin_round(self, context_key, context_value):
        if torch.is_grad_enabled():
            raise ValueError("Sliding draft KV is inference-only")
        slot = self.prefix
        if not slot.owns(context_key, context_value):
            raise ValueError("Sliding draft KV requires its own verified prefix")
        self.key, self.value = slot.key, slot.value
        self.length = self.verified_length = slot.length
        self.tail = slot.start + context_key.shape[-2]

    def append_draft(self, context_key, context_value, key, value):
        if torch.is_grad_enabled():
            raise ValueError("Sliding draft KV is inference-only")
        if self.verified_length != self.prefix.length or not self.prefix.owns(
            context_key, context_value
        ):
            raise ValueError("Sliding draft KV requires its current verified prefix")
        step = self.length - self.verified_length
        if (
            self.length >= self.capacity
            or step >= self.prefix.max_draft_tokens
            or key.shape != value.shape
            or key.shape != (*self.key.shape[:-2], 1, self.key.shape[-1])
        ):
            raise ValueError("Sliding draft KV requires one row within capacity")
        end = self.tail + step + 1
        self.key[..., end - 1 : end, :].copy_(key)
        self.value[..., end - 1 : end, :].copy_(value)
        self.length += 1
        span = slice(max(0, end - self.prefix.window), end)
        return self.key[..., span, :], self.value[..., span, :]


class InplaceStepKV(ReusableDraftKV):
    """Use the unused tail of each independent decoder's verified KV buffer."""

    def __init__(self, step_buffers):
        if not step_buffers:
            raise ValueError("In-place step KV requires at least one decoder buffer")
        super().__init__(step_buffers[0].capacity, step_specific_context=True)
        self.step_buffers = step_buffers
        # Logical attention visits can share the same physical layer. Preserve
        # each visit's own short trajectory when another visit reuses the tail.
        self._keys = []
        self._values = []

    def begin_round(self, context_key, context_value):
        length = self._prefix_length(context_key, context_value)
        self._keys.clear()
        self._values.clear()
        self.length = self.verified_length = length

    def append_draft(self, context_key, context_value, key, value):
        if torch.is_grad_enabled():
            raise ValueError("In-place step KV is inference-only")
        step = len(self._keys)
        if step >= len(self.step_buffers) or self.length >= self.capacity:
            raise ValueError("In-place step KV capacity exceeded")
        slot = self.step_buffers[step]
        if (
            slot.length != self.verified_length
            or context_key.data_ptr() != slot.key.data_ptr()
            or context_value.data_ptr() != slot.value.data_ptr()
            or key.shape != value.shape
            or key.shape != (*slot.key.shape[:-2], 1, slot.key.shape[-1])
        ):
            raise ValueError(
                "In-place step KV requires the current decoder prefix and one token"
            )
        self._keys.append(key)
        self._values.append(value)
        self.key, self.value = slot.key, slot.value
        self.length += 1
        # Never advance slot.length. The next round overwrites even accepted
        # synthetic rows with new target-conditioned projections.
        for storage, rows in ((self.key, self._keys), (self.value, self._values)):
            tail = storage[..., self.verified_length : self.length, :]
            if step:
                torch.cat(rows, dim=-2, out=tail)
            else:
                tail.copy_(rows[0])
        return self.key[..., : self.length, :], self.value[..., : self.length, :]
