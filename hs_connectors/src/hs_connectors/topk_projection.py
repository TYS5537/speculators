"""Project raw Qwen-style teacher states to adaptive, ragged vocabulary rows."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional

_BLOCK_ROWS = 64
_INITIAL_K = 128
_PLAIN_RMSNORM = {"qwen3", "qwen3_moe", "qwen2", "qwen2_moe", "llama"}


def _weight_map(directory: Path) -> dict[str, str]:
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        return json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    with safe_open(directory / "model.safetensors", framework="pt") as f:
        return dict.fromkeys(f.keys(), "model.safetensors")


def _load_weight(
    directory: Path, weights: dict[str, str], name: str, shape: tuple[int, ...]
) -> torch.Tensor:
    shard = weights.get(name)
    if not shard or Path(shard).name != shard:
        raise ValueError(f"Missing or invalid Top-K verifier weight: {name}")
    with safe_open(directory / shard, framework="pt") as f:
        weight = f.get_tensor(name)
    if weight.shape != shape or not weight.is_floating_point():
        raise ValueError(f"Invalid Top-K verifier weight shape or dtype: {name}")
    return weight


def _select(
    logits: torch.Tensor, threshold: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compact each row to the shortest prefix covering the requested mass."""
    rows, vocab = logits.shape
    scores = logits.float()
    peak, argmax = scores.max(dim=1, keepdim=True)
    scores.sub_(peak).exp_()
    denominator = scores.sum(dim=1, keepdim=True)
    # torch.topk can choose another tied token. Mark the CE label as first
    # and restore its true weight (exp(peak - peak)) after selection.
    scores.scatter_(1, argmax, 2.0)
    k = vocab if threshold == 1 else min(_INITIAL_K, vocab)
    active = torch.arange(rows, device="cpu")
    ids = [torch.empty(0, dtype=torch.int32, device="cpu")] * rows
    probs = [torch.empty(0, device="cpu")] * rows
    tail = torch.empty(rows, dtype=torch.float32, device="cpu")
    while True:
        values, indices = scores.topk(k, dim=1)
        values[:, 0] = 1
        values = values.div_(denominator).cpu()
        indices = indices.int().cpu()
        # Accumulate stored FP32 probabilities in higher precision on the host.
        cumulative = values.cumsum(dim=1, dtype=torch.float64)
        if not torch.isfinite(cumulative[:, -1]).all():
            raise ValueError("Non-finite Top-K teacher distribution")
        counts = (cumulative < threshold).sum(dim=1) + 1
        if threshold == 1:
            counts.fill_(vocab)
        counts.clamp_max_(vocab)
        for i, (row, count) in enumerate(
            zip(active.tolist(), counts.tolist(), strict=True)
        ):
            if count <= k:
                ids[row] = indices[i, :count]
                probs[row] = values[i, :count]
                tail[row] = 0 if count == vocab else 1 - cumulative[i, count - 1]
        # Widen only diffuse rows. A single uncertain token must not force a
        # full-vocabulary sort for every other token in this projection chunk.
        pending = (counts > k).nonzero().flatten()
        if not pending.numel():
            break
        active = active[pending]
        select = pending.to(scores.device, dtype=torch.int32)
        scores = scores.index_select(0, select)
        denominator = denominator.index_select(0, select)
        k = min(k * 8, vocab)
    lengths = torch.tensor([len(row) for row in ids], dtype=torch.long, device="cpu")
    return lengths, torch.cat(ids), torch.cat(probs), tail.clamp_min_(0)


@dataclass(frozen=True)
class TopKProjector:
    """Frozen verifier norm and output head shared by the SpecZip writers."""

    norm: torch.Tensor
    head: torch.Tensor
    eps: float

    @property
    def vocab_size(self) -> int:
        return self.head.shape[0]

    @property
    def hidden_size(self) -> int:
        return self.head.shape[1]

    @classmethod
    def from_pretrained(
        cls, model: str | Path, device: str | torch.device = "cpu"
    ) -> TopKProjector:
        """Read just the two projection weights from a local HF checkpoint."""
        directory = Path(model)
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if config.get("model_type") not in _PLAIN_RMSNORM:
            raise ValueError("Top-K requires a supported plain RMSNorm verifier")
        eps = config["rms_norm_eps"]
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("Invalid verifier rms_norm_eps")
        width, vocab = config["hidden_size"], config["vocab_size"]
        weights = _weight_map(directory)
        if "lm_head.bias" in weights:
            raise ValueError("Top-K requires a bias-free verifier LM head")
        head_name = "lm_head.weight"
        if head_name not in weights and config.get("tie_word_embeddings"):
            head_name = "model.embed_tokens.weight"
        norm = _load_weight(directory, weights, "model.norm.weight", (width,))
        head = _load_weight(directory, weights, head_name, (vocab, width))
        return cls(
            norm.to(device=device, dtype=torch.bfloat16),
            head.to(device=device, dtype=torch.bfloat16),
            eps,
        )

    @torch.no_grad()
    def __call__(
        self, teacher: torch.Tensor, threshold: float
    ) -> dict[str, torch.Tensor]:
        if not 0 < threshold <= 1:
            raise ValueError("Top-K teacher threshold must be in (0, 1]")
        if teacher.shape[1:] != (self.hidden_size,):
            raise ValueError("Top-K teacher width must match the verifier")
        lengths, ids, probs, tails = [], [], [], []
        for start in range(0, len(teacher), _BLOCK_ROWS):
            # Match Qwen3RMSNorm's FP32 reduction and BF16 weight multiplication.
            x = teacher[start : start + _BLOCK_ROWS].to(self.head.device).float()
            x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
            with torch.autocast(device_type=self.head.device.type, enabled=False):
                logits = functional.linear(self.norm * x.bfloat16(), self.head)
            size, tokens, values, tail = _select(logits, threshold)
            lengths.append(size)
            ids.append(tokens)
            probs.append(values)
            tails.append(tail)
        offsets = torch.zeros(len(teacher) + 1, dtype=torch.long, device="cpu")
        if lengths:
            torch.cumsum(torch.cat(lengths), dim=0, out=offsets[1:])
        return {
            "speczip_teacher_offsets": offsets,
            "speczip_teacher_ids": torch.cat(ids)
            if ids
            else torch.empty(0, dtype=torch.int32, device="cpu"),
            "speczip_teacher_probs": torch.cat(probs)
            if probs
            else torch.empty(0, dtype=torch.float32, device="cpu"),
            "speczip_teacher_tail": torch.cat(tails)
            if tails
            else torch.empty(0, dtype=torch.float32, device="cpu"),
        }
