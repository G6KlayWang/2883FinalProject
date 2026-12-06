"""Causal temporal transformer adapted from pinned Diffusion Forcing475e0bc."""

import math
import torch
from torch import nn


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        if dimension < 4 or dimension % 2:
            raise ValueError("Sinusoidal dimension must be even and at least4")
        self.dimension = dimension

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        half = self.dimension // 2
        frequencies = torch.exp(
            torch.arange(half, device=indices.device, dtype=torch.float32)
            * (-math.log(10000) / (half - 1))
        )
        phase = indices.float()[..., None] * frequencies
        return torch.cat((phase.sin(), phase.cos()), dim=-1)


class CausalTransformer(nn.Module):
    def __init__(
        self,
        *,
        width: int = 256,
        layers: int = 4,
        heads: int = 8,
        feedforward: int = 1024
    ):
        super().__init__()
        self.k_embed = SinusoidalEmbedding(width // 2)
        self.position_embed = SinusoidalEmbedding(width)
        self.input = nn.Sequential(
            nn.Linear(138 + width // 2, width), nn.ReLU(), nn.Linear(width, width)
        )
        layer = nn.TransformerEncoderLayer(
            width,
            heads,
            feedforward,
            dropout=0.0,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=layers, enable_nested_tensor=False
        )
        self.output = nn.Linear(width, 138)

    def forward(self, tokens: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
        if (
            tokens.ndim != 3
            or tokens.shape[-1] != 138
            or levels.shape != tokens.shape[:2]
        ):
            raise ValueError("Expected tokens(B,W,138) and per-token levels(B,W)")
        embedded = self.input(torch.cat((tokens, self.k_embed(levels)), dim=-1))
        embedded = (
            embedded
            + self.position_embed(torch.arange(tokens.shape[1], device=tokens.device))[
                None
            ]
        )
        mask = nn.Transformer.generate_square_subsequent_mask(
            tokens.shape[1], device=tokens.device
        )
        return self.output(self.transformer(embedded, mask=mask, is_causal=True))
