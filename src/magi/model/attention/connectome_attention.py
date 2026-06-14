"""
ConnectomeAttention — cross-compartment attention gated by SC/FC connectivity.

Used by FrontalRouter to route information between brain compartments based
on structural and functional connectivity matrices.

Spec: docs/blueprint.md (FrontalRouter compartment)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConnectomeAttention(nn.Module):
    """Cross-compartment attention with connectome-based gating.

    Args:
        hidden_dim: Model hidden dimension.
        n_heads: Number of attention heads.
        n_compartments: Total number of compartments.
        dropout: Attention dropout.
    """

    def __init__(
        self,
        hidden_dim: int,
        n_heads: int = 4,
        n_compartments: int = 9,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.n_compartments = n_compartments

        # Learnable connectome (SC + FC combined into one matrix)
        self.connectome = nn.Parameter(
            torch.randn(n_compartments, n_compartments) * 0.01
        )
        self.sc_bias = nn.Parameter(torch.zeros(n_compartments, n_compartments))
        self.fc_bias = nn.Parameter(torch.zeros(n_compartments, n_compartments))

        self.attn = nn.MultiheadAttention(
            hidden_dim, n_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def get_effective_connectivity(self) -> torch.Tensor:
        """Return [C, C] connectivity matrix bounded [0, 1]."""
        sc = self.connectome + self.sc_bias
        fc = self.connectome + self.fc_bias
        return torch.sigmoid((sc + fc) / 2.0)

    def forward(
        self,
        compartment_states: torch.Tensor,  # [B, C, H] stacked compartment outputs
        query_idx: Optional[int] = None,
    ) -> torch.Tensor:
        """Route information between compartments via connectome-gated attention.

        Args:
            compartment_states: [B, C, H] stacked compartment representations.
            query_idx: Index of querying compartment (default: mean of all).

        Returns:
            [B, H] context vector for the query compartment.
        """
        B, C, H = compartment_states.shape
        effective = self.get_effective_connectivity()

        # Query: mean of all compartments or specific compartment
        if query_idx is not None:
            q = compartment_states[:, query_idx : query_idx + 1, :]  # [B, 1, H]
        else:
            q = compartment_states.mean(dim=1, keepdim=True)  # [B, 1, H]

        kv = compartment_states  # [B, C, H]

        # Connectome mask
        conn_row = effective[query_idx if query_idx is not None else 0, :]
        key_mask = (conn_row < 0.2).unsqueeze(0)  # [1, C]
        # Only apply mask if any compartment is below threshold
        if not key_mask.any():
            key_mask = None

        attn_out, _ = self.attn(q, kv, kv, key_padding_mask=key_mask)
        return self.norm(q.squeeze(1) + attn_out.squeeze(1))
