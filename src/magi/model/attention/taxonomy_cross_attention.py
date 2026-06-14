"""
TaxonomyCrossAttention — frozen taxonomy node cross-attention with gate bias injection.

Adapted from the AttributeGatedCrossAttention pattern in:
  - experiments/v003/src/core/gated_cross_attn.py
  - src/magi/variants/taxonomy_gpt.py (inlined version)

Three bias signals injected into attention scores before softmax:
  axis_bias   [B,T,N] — per-token taxonomy prior from SixW1HRouter
  gate_mask   [N] bool — R/Y/G hard block (RED nodes → -inf)
  contrib_bias [N] float — G-lock bonus from contributes_to graph

Spec: docs/6w1h_trust_engine.md
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class TaxonomyCrossAttention(nn.Module):
    """Multi-head cross-attention from token sequence to frozen taxonomy node HVs.

    Q: projected from token hidden states [B, T, d_model]
    K, V: projected from frozen taxonomy node HVs [N, d_node]
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_node: int = 10000,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_node, d_model, bias=False)
        self.v_proj = nn.Linear(d_node, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,  # [B, T, d_model]
        node_hvs: torch.Tensor,  # [N_cand, d_node]
        axis_bias: Optional[torch.Tensor] = None,  # [B, T, N_cand]
        gate_mask: Optional[torch.Tensor] = None,  # [N_cand] bool
        contrib_bias: Optional[torch.Tensor] = None,  # [N_cand] float
    ) -> torch.Tensor:
        B, T, _ = x.shape
        N = node_hvs.size(0)

        Q = self.q_proj(x)  # [B, T, d_model]
        K = self.k_proj(node_hvs)  # [N, d_model]
        V = self.v_proj(node_hvs)  # [N, d_model]

        # Multi-head reshape
        Q = Q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)  # [B,H,T,dh]
        K = K.view(N, self.n_heads, self.d_head).permute(1, 0, 2)  # [H,N,dh]
        V = V.view(N, self.n_heads, self.d_head).permute(1, 0, 2)  # [H,N,dh]

        scale = math.sqrt(self.d_head)
        scores = torch.einsum("bhtd,hnd->bhtn", Q, K) / scale

        # Taxonomy prior bias
        if axis_bias is not None:
            scores = scores + axis_bias.unsqueeze(1)  # [B,1,T,N]

        # G-lock propagation bonus
        if contrib_bias is not None:
            scores = scores + contrib_bias.view(1, 1, 1, N)

        # R/Y/G hard block
        if gate_mask is not None:
            inf_mask = torch.zeros(N, device=x.device)
            inf_mask[~gate_mask] = float("-inf")
            scores = scores + inf_mask.view(1, 1, 1, N)

        attn = self.dropout(F.softmax(scores, dim=-1))
        out = torch.einsum("bhtn,hnd->bhtd", attn, V)
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.out_proj(out)
