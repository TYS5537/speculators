"""Parallel token prediction within one LEAGLE decoder step."""

import torch
from torch import nn
from torch.nn import functional


class BlockHead(nn.Module):
    """Keep the AR state at offset zero and predict residuals for later offsets."""

    def __init__(self, hidden_size, block_size, initializer_range):
        super().__init__()
        rank = min(256, hidden_size)
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, (block_size - 1) * hidden_size, bias=False)
        for layer in (self.down, self.up):
            nn.init.normal_(layer.weight, std=initializer_range)

    def forward(self, hidden, width):
        # Only read the trained offsets needed for this block, including a short
        # final block. Offset-major layout keeps packed trajectories contiguous.
        batch, rows, size = hidden.shape
        weights = self.up.weight[: (width - 1) * size]
        residual = functional.linear(functional.silu(self.down(hidden)), weights)
        residual = residual.view(batch, rows, width - 1, size).transpose(1, 2)
        first = hidden.unsqueeze(1)
        return torch.cat((first, first + residual), dim=1).flatten(1, 2)


def pool_block_embeddings(embeddings):
    """Fold the previous block into one ordered input, favoring recent tokens."""
    width = embeddings.shape[-2]
    weights = torch.arange(
        1, width + 1, dtype=embeddings.dtype, device=embeddings.device
    )
    return (embeddings * weights[:, None]).sum(-2) / (width * (width + 1) / 2)
