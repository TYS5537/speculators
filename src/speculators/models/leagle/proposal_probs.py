"""Request-local storage for the distribution used to sample LEAGLE tokens."""

from dataclasses import dataclass

import torch

from speculators.models.leagle.sparse_candidates import SparseCandidateLogits
from speculators.proposals.sampling import logits_to_probs, sample_from_probs


@dataclass(frozen=True)
class DraftProbabilities:
    """FP32 q in draft-vocabulary order or compact rows of target token IDs."""

    values: torch.Tensor
    vocab_size: int
    indices: torch.Tensor | None = None
    fast_temp_one: bool = False
    fused_sampling: bool = False

    @classmethod
    def allocate(cls, draft, capacity, device):
        sparse = draft.sparse_candidates
        width = draft.candidate_top_k if sparse else draft.draft_vocab_size
        shape = (1, capacity, width)
        return cls(
            torch.empty(shape, device=device, dtype=torch.float32),
            draft.config.target_vocab_size,
            torch.empty(shape, device=device, dtype=torch.long) if sparse else None,
            fast_temp_one=getattr(draft, "fast_temp_one", False),
            fused_sampling=getattr(draft, "fused_sampling", False),
        )

    def prefix(self, count):
        """Hide unused rows from longer previous rounds."""
        if count == self.values.shape[1]:
            return self
        return DraftProbabilities(
            self.values[:, :count],
            self.vocab_size,
            None if self.indices is None else self.indices[:, :count],
            fast_temp_one=self.fast_temp_one,
            fused_sampling=self.fused_sampling,
        )

    def sample(self, logits, temperature, step, target_token_ids):
        sparse = isinstance(logits, SparseCandidateLogits)
        if temperature <= 0 or sparse != (self.indices is not None):
            raise ValueError("Probability reuse requires matching sampled proposals")
        scores = logits.values if sparse else logits
        end = step + scores.shape[1]
        rows = self.values[:, step:end]
        # Sample directly from the same rows consumed by the verifier. No
        # concatenated logits or duplicate softmax over the full vocabulary.
        sampled = None
        if self.fused_sampling:
            from .fused_sampling import fused_sample  # noqa: PLC0415

            sampled = fused_sample(scores, temperature, rows)
        if sampled is None:
            logits_to_probs(
                scores, temperature, out=rows, fast_temp_one=self.fast_temp_one
            )
            sampled = sample_from_probs(rows)
        if self.indices is None:
            return target_token_ids(sampled)
        ids = self.indices[:, step:end]
        ids.copy_(target_token_ids(logits.indices))
        return ids.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
