"""
FrontalRouter — Executive function: connectome-gated cross-compartment attention.
HOW (plan) — routes information between compartments.

Adapted from: src/magi/variants/brain_moe.py (originally legacy/src_000)

Primary axis: HOW (L2 — gated by WHAT + WHEN)
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from magi.model.compartments.base import BaseCompartment, CompartmentOutput
from magi.types import AxisID, CompartmentID


class FrontalRouter(BaseCompartment):
    """Executive function: connectome-gated cross-compartment attention."""

    compartment_id = CompartmentID.FRONTAL
    primary_axis = AxisID.HOW
    curriculum_level = 3

    def __init__(
        self,
        hidden_dim: int,
        n_heads: int = 4,
        n_compartments: int = 9,
        dropout: float = 0.1,
    ):
        super().__init__(hidden_dim)
        self.n_compartments = n_compartments
        # Learnable connectome (no SC/FC data → random init)
        self.connectome = nn.Parameter(
            torch.randn(n_compartments, n_compartments) * 0.01
        )
        self.gate_proj = nn.Linear(hidden_dim, n_compartments)
        self.attn = nn.MultiheadAttention(
            hidden_dim, n_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def get_effective_connectivity(self) -> torch.Tensor:
        return torch.sigmoid(self.connectome)

    def forward(
        self,
        compartment_states: Dict[CompartmentID, torch.Tensor],
        query_compartment: CompartmentID | None = None,
        **kwargs,
    ) -> CompartmentOutput:
        # Default: route from all compartments to a unified context
        effective = self.get_effective_connectivity()
        comp_list = list(compartment_states.keys())
        if not comp_list:
            return CompartmentOutput(
                hidden_states=torch.zeros(1, self.hidden_dim),
            )

        # Stack compartment states: each is [B, H] or [B, T, H]; ensure 2D
        stacked = []
        for c in comp_list:
            s = compartment_states[c]
            if s.dim() == 3:
                s = s.mean(dim=1)  # [B, T, H] → [B, H]
            stacked.append(s)
        kv = torch.stack(stacked, dim=1)  # [B, C, H]
        q = kv.mean(dim=1, keepdim=True)  # [B, 1, H] — query is mean of all

        # Mask low-connectivity compartments (skip if too few compartments)
        B = kv.shape[0]
        conn_mask = effective[0, : len(comp_list)]
        if (conn_mask < 0.2).any():
            # Only apply mask if some compartments are below threshold
            key_mask = (conn_mask < 0.2).unsqueeze(0).expand(B, -1)
        else:
            key_mask = None

        attn_out, _ = self.attn(q, kv, kv, key_padding_mask=key_mask)

        return CompartmentOutput(
            hidden_states=self.norm(q.squeeze(1) + attn_out.squeeze(1)),
            metadata={"connectivity_mean": effective.mean().item()},
        )
