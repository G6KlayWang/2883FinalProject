"""Action-conditioned autoregressive predictor adapted from pinned LeWM."""

import torch
from torch import nn
import torch.nn.functional as F


def modulate(
    value: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    return value * (1 + scale) + shift


class Embedder(nn.Module):
    """The upstream Conv1d action patch embedder and two-layer MLP."""

    def __init__(
        self,
        *,
        input_dim: int = 10,
        smoothed_dim: int = 10,
        emb_dim: int = 128,
        mlp_scale: int = 4
    ):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, smoothed_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        if actions.ndim != 3 or actions.shape[-1] != 10:
            raise ValueError("Action Embedder expects (batch,time,10)")
        values = actions.float().permute(0, 2, 1)
        return self.embed(self.patch_embed(values).permute(0, 2, 1))


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, dropout: float):
        super().__init__()
        inner = heads * dim_head
        self.heads = heads
        self.scale = dim_head**-0.5
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))

    def forward(self, values: torch.Tensor, *, causal: bool = True) -> torch.Tensor:
        values = self.norm(values)
        batch, steps, _ = values.shape
        q, k, v = self.to_qkv(values).chunk(3, dim=-1)
        q, k, v = (
            item.reshape(batch, steps, self.heads, -1).transpose(1, 2)
            for item in (q, k, v)
        )
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=causal,
        )
        attended = attended.transpose(1, 2).reshape(batch, steps, -1)
        return self.to_out(attended)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)


class ConditionalBlock(nn.Module):
    def __init__(
        self, dim: int, heads: int, dim_head: int, mlp_dim: int, dropout: float
    ):
        super().__init__()
        self.attn = Attention(dim, heads, dim_head, dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, values: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.adaLN_modulation(
            condition
        ).chunk(6, dim=-1)
        values = values + gate_a * self.attn(
            modulate(self.norm1(values), shift_a, scale_a), causal=True
        )
        return values + gate_m * self.mlp(
            modulate(self.norm2(values), shift_m, scale_m)
        )


class ARPredictor(nn.Module):
    """Three-position causal transformer with action-conditioned AdaLN-zero."""

    def __init__(
        self,
        *,
        num_frames: int = 3,
        input_dim: int = 128,
        hidden_dim: int = 128,
        output_dim: int = 128,
        depth: int = 6,
        heads: int = 16,
        dim_head: int = 64,
        mlp_dim: int = 2048,
        dropout: float = 0.1,
        emb_dropout: float = 0.0
    ):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, input_dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.input_proj = (
            nn.Identity()
            if input_dim == hidden_dim
            else nn.Linear(input_dim, hidden_dim)
        )
        self.cond_proj = (
            nn.Identity()
            if input_dim == hidden_dim
            else nn.Linear(input_dim, hidden_dim)
        )
        self.layers = nn.ModuleList(
            ConditionalBlock(hidden_dim, heads, dim_head, mlp_dim, dropout)
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.output_proj = (
            nn.Identity()
            if hidden_dim == output_dim
            else nn.Linear(hidden_dim, output_dim)
        )

    def forward(
        self, features: torch.Tensor, action_embeddings: torch.Tensor
    ) -> torch.Tensor:
        if features.ndim != 3 or features.shape[-1] != 128:
            raise ValueError("ARPredictor expects (batch,time,128) features")
        if action_embeddings.shape[:2] != features.shape[:2]:
            raise ValueError("Feature/action time dimensions must match")
        steps = features.shape[1]
        if steps < 1 or steps > self.pos_embedding.shape[1]:
            raise ValueError("History length must be between one and three")
        values = self.dropout(self.input_proj(features + self.pos_embedding[:, :steps]))
        condition = self.cond_proj(action_embeddings)
        for block in self.layers:
            values = block(values, condition)
        return self.output_proj(self.norm(values))


class PredictionProjection(nn.Module):
    """Upstream MLP applied after flattening batch and sequence positions."""

    def __init__(self, dim: int = 128, hidden: int = 2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 3 or values.shape[-1] != 128:
            raise ValueError("Prediction projection expects (batch,time,128)")
        batch, steps, width = values.shape
        projected = self.net(values.reshape(batch * steps, width))
        return projected.reshape(batch, steps, width)


class Predictor(nn.Module):
    """LeWM predictor and pred_proj; input actions already use the shared scale."""

    def __init__(self, *, depth: int = 6, dropout: float = 0.1):
        super().__init__()
        self.action_encoder = Embedder()
        self.predictor = ARPredictor(depth=depth, dropout=dropout)
        self.pred_proj = PredictionProjection()

    def forward(self, features: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[-1] != 128:
            raise ValueError("Predictor expects (batch,time,128) features")
        if actions.shape != (*features.shape[:2], 10):
            raise ValueError("Predictor actions must match history as (batch,time,10)")
        action_embeddings = self.action_encoder(actions)
        hidden = self.predictor(features, action_embeddings)
        return self.pred_proj(hidden)
