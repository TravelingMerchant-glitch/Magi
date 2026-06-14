"""
ParietalExpert — Cross-attention to MAG taxonomy nodes with domain masking.
WHERE/WHICH → K vectors, spatial binding.

Adapted from: src/magi/variants/brain_moe.py (originally legacy/src_000)

Primary axis: WHERE (L1)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from magi.model.compartments.base import BaseCompartment, CompartmentOutput
from magi.types import AxisID, CompartmentID


class ParietalExpert(BaseCompartment):
    """Cross-attention to taxonomy nodes with Domain Attribution Matrix masking."""

    compartment_id = CompartmentID.PARIETAL
    primary_axis = AxisID.WHERE
    curriculum_level = 1

    def __init__(
        self,
        hidden_dim: int,
        n_heads: int = 4,
        n_taxonomy_nodes: int = 435,
        dropout: float = 0.1,
    ):
        super().__init__(hidden_dim)
        self.n_heads = n_heads
        # MAG node embeddings (learnable, unlike the frozen taxonomy in taxonomy_gpt variant)
        self.mag_embeddings = nn.Parameter(
            torch.randn(n_taxonomy_nodes, hidden_dim) * 0.02
        )
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, n_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        domain_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> CompartmentOutput:
        B, T, H = hidden_states.shape
        N = self.mag_embeddings.shape[0]

        mag = self.mag_embeddings.unsqueeze(0).expand(B, -1, -1)  # [B, N, H]

        key_mask = None
        if domain_mask is not None:
            key_mask = ~domain_mask.unsqueeze(0).expand(B, -1)

        attn_out, attn_weights = self.cross_attn(
            hidden_states, mag, mag, key_padding_mask=key_mask
        )

        return CompartmentOutput(
            hidden_states=self.norm(hidden_states + self.dropout(attn_out)),
            metadata={"attn_weights_shape": list(attn_weights.shape)},
        )
