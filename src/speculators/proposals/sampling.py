"""Temperature sampling shared by autoregressive draft proposals and evaluation."""

import math

import torch


def validate_temperature(temperature: float) -> None:
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and >= 0")


def logits_to_probs(
    logits: torch.Tensor,
    temperature: float,
    *,
    out: torch.Tensor | None = None,
    fast_temp_one: bool = False,
) -> torch.Tensor:
    """FP32 sampling distribution; temperature zero is a greedy point mass."""
    validate_temperature(temperature)
    if out is not None and (
        out.shape != logits.shape
        or out.dtype != torch.float32
        or out.device != logits.device
    ):
        raise ValueError("Expected FP32 storage matching the logits shape and device")
    if temperature == 0:
        greedy = torch.nn.functional.one_hot(
            logits.argmax(dim=-1), num_classes=logits.shape[-1]
        ).float()
        return greedy if out is None else out.copy_(greedy)
    scores = logits.float()
    if not fast_temp_one or temperature != 1.0:
        # Center before division to avoid overflow at small positive temperatures.
        # At unit temperature, FP32 softmax can do its own centering.
        scores = (scores - scores.amax(dim=-1, keepdim=True)) / temperature
    if out is None:
        return torch.softmax(scores, dim=-1)
    try:
        return torch.softmax(scores, dim=-1, out=out)
    except NotImplementedError:
        # Some accelerators only register the allocating softmax variant.
        return out.copy_(torch.softmax(scores, dim=-1))


def sample_from_probs(probs: torch.Tensor) -> torch.Tensor:
    """Sample the final dimension; multinomial also normalizes residual weights."""
    sampled = torch.multinomial(probs.reshape(-1, probs.shape[-1]), num_samples=1)
    return sampled.reshape(probs.shape[:-1])


def sample_from_logits(
    logits: torch.Tensor, temperature: float, *, fast_temp_one: bool = False
) -> torch.Tensor:
    validate_temperature(temperature)
    if temperature == 0:
        return logits.argmax(dim=-1)  # Preserve the greedy path's RNG state.
    return sample_from_probs(
        logits_to_probs(logits, temperature, fast_temp_one=fast_temp_one)
    )
