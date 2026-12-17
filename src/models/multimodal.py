"""Tabular/omic MLP baseline and Gated Multimodal Fusion architectures.

Provides:
- ``TabularEncoder`` and ``TabularClassifier`` for clinical-only, RNA-only, or
  clinical+RNA tabular baselines.
- ``GatedMultimodalClassifier`` fusing WSI representations from ``GatedABMILEncoder``
  with tabular/omic embeddings via a Gated Multimodal Unit (GMU) plus optional
  modality dropout for robustness under inter-hospital distribution shift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from src.models.abmil import GatedABMILEncoder


@dataclass
class MultimodalOutput:
    """Structured output returned by unimodal and multimodal models."""

    logits: torch.Tensor
    attention_weights: Optional[torch.Tensor] = None
    gate_values: Optional[torch.Tensor] = None
    fused_embedding: Optional[torch.Tensor] = None


class TabularEncoder(nn.Module):
    """Compact MLP encoder with LayerNorm, GELU, and Dropout for clinical/omic vectors."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        out_dim: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TabularClassifier(nn.Module):
    """Unimodal tabular/molecular MLP baseline."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        out_dim: int = 64,
        num_classes: int = 3,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.encoder = TabularEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_dim, num_classes),
        )

    def forward(
        self,
        tile_embeddings: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        tabular: Optional[torch.Tensor] = None,
    ) -> MultimodalOutput:
        if tabular is None:
            raise ValueError("TabularClassifier requires `tabular` input.")
        emb = self.encoder(tabular)
        logits = self.head(emb)
        return MultimodalOutput(logits=logits, fused_embedding=emb)


class GatedMultimodalClassifier(nn.Module):
    """Gated Multimodal Fusion combining WSI Gated-ABMIL with tabular/omic features.

    Given WSI slide embedding ``z_w`` and tabular/omic embedding ``z_t``, both
    are projected to a shared latent space ``fusion_dim`` and combined via a
    learned per-dimension sigmoid gate:

        h_w = tanh(W_w z_w),   h_t = tanh(W_t z_t)
        g   = sigmoid(W_g [z_w; z_t])
        z   = LayerNorm(g * h_w + (1 - g) * h_t)

    Optionally supports simple concatenation fusion (``fusion_type="concat"``)
    for architectural ablation.
    """

    def __init__(
        self,
        wsi_input_dim: int = 1536,
        tabular_input_dim: int = 10,
        abmil_hidden_dim: int = 256,
        abmil_attention_dim: int = 128,
        tabular_hidden_dim: int = 64,
        tabular_out_dim: int = 64,
        fusion_dim: int = 128,
        num_classes: int = 3,
        dropout: float = 0.25,
        fusion_type: str = "gated",
        modality_dropout_p: float = 0.10,
    ) -> None:
        super().__init__()
        if fusion_type not in {"gated", "concat"}:
            raise ValueError(f"Unsupported fusion_type: {fusion_type}")
        self.fusion_type = fusion_type
        self.modality_dropout_p = modality_dropout_p

        self.wsi_encoder = GatedABMILEncoder(
            input_dim=wsi_input_dim,
            hidden_dim=abmil_hidden_dim,
            attention_dim=abmil_attention_dim,
            dropout=dropout,
        )
        self.tab_encoder = TabularEncoder(
            input_dim=tabular_input_dim,
            hidden_dim=tabular_hidden_dim,
            out_dim=tabular_out_dim,
            dropout=dropout,
        )

        self.wsi_proj = nn.Linear(abmil_hidden_dim, fusion_dim)
        self.tab_proj = nn.Linear(tabular_out_dim, fusion_dim)

        if fusion_type == "gated":
            self.gate_net = nn.Sequential(
                nn.Linear(abmil_hidden_dim + tabular_out_dim, fusion_dim),
                nn.Sigmoid(),
            )
            self.fusion_norm = nn.LayerNorm(fusion_dim)
            classifier_in = fusion_dim
        else:
            self.fusion_norm = nn.LayerNorm(2 * fusion_dim)
            classifier_in = 2 * fusion_dim

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(classifier_in, fusion_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim // 2, num_classes),
        )

    def forward(
        self,
        tile_embeddings: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        tabular: Optional[torch.Tensor] = None,
    ) -> MultimodalOutput:
        if tabular is None:
            raise ValueError("GatedMultimodalClassifier requires `tabular` input.")

        z_w, attn_weights = self.wsi_encoder(tile_embeddings, mask=mask)
        z_t = self.tab_encoder(tabular)

        # Light modality dropout during training discourages single-modality collapse
        if self.training and self.modality_dropout_p > 0.0:
            batch_size = z_w.size(0)
            drop_draw = torch.rand(batch_size, 1, device=z_w.device)
            drop_w = (drop_draw < self.modality_dropout_p).to(z_w.dtype)
            drop_t = (
                (drop_draw >= self.modality_dropout_p)
                & (drop_draw < 2.0 * self.modality_dropout_p)
            ).to(z_t.dtype)
            z_w = z_w * (1.0 - drop_w)
            z_t = z_t * (1.0 - drop_t)

        h_w = torch.tanh(self.wsi_proj(z_w))
        h_t = torch.tanh(self.tab_proj(z_t))

        gate: Optional[torch.Tensor] = None
        if self.fusion_type == "gated":
            gate = self.gate_net(torch.cat([z_w, z_t], dim=-1))
            fused = self.fusion_norm(gate * h_w + (1.0 - gate) * h_t)
        else:
            fused = self.fusion_norm(torch.cat([h_w, h_t], dim=-1))

        logits = self.classifier(fused)
        return MultimodalOutput(
            logits=logits,
            attention_weights=attn_weights,
            gate_values=gate,
            fused_embedding=fused,
        )
