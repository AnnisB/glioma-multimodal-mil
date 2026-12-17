"""Gated Attention-Based Multiple Instance Learning (ABMIL) for WSI embeddings.

Implements the gated attention pooling mechanism of Ilse et al. (ICML 2018)
with padded mini-batch support so variable-length bags of foundation-model
tile embeddings (e.g., UNI2-h 1536-D vectors) train efficiently on GPU while
preserving exact per-tile attention weights for interpretability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ABMILOutput:
    """Structured output returned by GatedABMIL."""

    logits: torch.Tensor
    slide_embedding: torch.Tensor
    attention_weights: torch.Tensor


class GatedABMILEncoder(nn.Module):
    """Slide-level encoder using gated attention pooling over tile embeddings.

    Args:
        input_dim: Dimension of frozen tile embeddings (1536 for UNI2-h).
        hidden_dim: Projected tile / slide representation dimension.
        attention_dim: Bottleneck dimension of the gated attention branches.
        dropout: Dropout rate applied after tile projection and attention gates.
    """

    def __init__(
        self,
        input_dim: int = 1536,
        hidden_dim: int = 256,
        attention_dim: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.attention_dim = attention_dim

        self.tile_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attention_v = nn.Sequential(
            nn.Linear(hidden_dim, attention_dim),
            nn.Tanh(),
        )
        self.attention_u = nn.Sequential(
            nn.Linear(hidden_dim, attention_dim),
            nn.Sigmoid(),
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_w = nn.Linear(attention_dim, 1)
        self.slide_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        tile_embeddings: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of tile bags into slide-level embeddings.

        Args:
            tile_embeddings: Tensor of shape ``[B, N, D]``.
            mask: Optional boolean tensor of shape ``[B, N]`` where ``True``
                indicates valid tiles and ``False`` indicates padding.

        Returns:
            ``(slide_embedding [B, hidden_dim], attention_weights [B, N])``
        """
        h = self.tile_proj(tile_embeddings)  # [B, N, H]
        gated = self.attention_v(h) * self.attention_u(h)  # [B, N, A]
        gated = self.attention_dropout(gated)
        raw_scores = self.attention_w(gated).squeeze(-1)  # [B, N]

        if mask is not None:
            raw_scores = raw_scores.masked_fill(~mask, -1e9)

        attn_weights = F.softmax(raw_scores, dim=-1)  # [B, N]
        if mask is not None:
            attn_weights = attn_weights * mask.to(attn_weights.dtype)
            attn_weights = attn_weights / attn_weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        slide_emb = torch.bmm(attn_weights.unsqueeze(1), h).squeeze(1)  # [B, H]
        slide_emb = self.slide_norm(slide_emb)
        return slide_emb, attn_weights


class GatedABMIL(nn.Module):
    """End-to-end WSI-only classifier built on top of ``GatedABMILEncoder``."""

    def __init__(
        self,
        input_dim: int = 1536,
        hidden_dim: int = 256,
        attention_dim: int = 128,
        num_classes: int = 3,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.encoder = GatedABMILEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            attention_dim=attention_dim,
            dropout=dropout,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        tile_embeddings: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> ABMILOutput:
        slide_emb, attn_weights = self.encoder(tile_embeddings, mask=mask)
        logits = self.classifier(slide_emb)
        return ABMILOutput(
            logits=logits,
            slide_embedding=slide_emb,
            attention_weights=attn_weights,
        )
