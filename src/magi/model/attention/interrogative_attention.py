"""
InterrogativeAttention — 6W1H-decomposed Q/K/V self-attention.

What/Who → Q (Query), Where/Which → K (Key), When/Why → V (Value),
How → Attention weight matrix & output projection.

The decomposition is applied as additive axis biases on top of standard
multi-head attention, not as hard separation. This allows the model to
use the 6W1H structure as a prior while still learning cross-axis interactions.

Spec: docs/6w1h_trust_engine.md, docs/6w1hDocuments/6w1h Transformers.txt
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class InterrogativeAttention(nn.Module):
    """Multi-head self-attention with 6W1H axis bias injection.

    Axis biases are added to Q/K/V projections based on token axis tags,
    providing a structural prior that WHAT tokens influence Q, WHERE tokens
    influence K, and WHEN tokens influence V.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dropout: float = 0.1,
        max_seq_len: int = 512,
        use_axis_bias: bool = True,
    ):
        super().__init__()
        assert hidden_size % num_heads == 0
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.use_axis_bias = use_axis_bias

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout)

        # Learnable per-axis biases (7 axes × head_dim)
        if use_axis_bias:
            self.axis_q_bias = nn.Parameter(torch.zeros(7, hidden_size))
            self.axis_k_bias = nn.Parameter(torch.zeros(7, hidden_size))
            self.axis_v_bias = nn.Parameter(torch.zeros(7, hidden_size))

        # Causal mask
        causal = torch.tril(torch.ones(max_seq_len, max_seq_len))
        self.register_buffer(
            "causal_mask",
            causal.view(1, 1, max_seq_len, max_seq_len),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,  # [B, T, H]
        axis_ids: Optional[torch.LongTensor] = None,  # [B, T]
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        output_attentions: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple]]:
        B, T, H = hidden_states.shape

        Q = self.q_proj(hidden_states)
        K = self.k_proj(hidden_states)
        V = self.v_proj(hidden_states)

        # Apply axis biases
        if self.use_axis_bias and axis_ids is not None:
            # axis_ids [B, T] → gather per-token bias [B, T, H]
            safe_ids = axis_ids.clamp(0, 6)
            q_bias = self.axis_q_bias[safe_ids]  # [B, T, H]
            k_bias = self.axis_k_bias[safe_ids]
            v_bias = self.axis_v_bias[safe_ids]
            Q = Q + q_bias * 0.1  # scaled to not dominate learned projections
            K = K + k_bias * 0.1
            V = V + v_bias * 0.1

        # Multi-head reshape
        Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # KV cache
        if past_key_value is not None:
            K = torch.cat([past_key_value[0], K], dim=2)
            V = torch.cat([past_key_value[1], V], dim=2)
        past_kv = (K.detach(), V.detach())

        # Attention scores
        scale = math.sqrt(self.head_dim)
        scores = (Q @ K.transpose(-2, -1)) / scale

        # Causal mask
        T_k = K.size(2)
        scores = scores.masked_fill(
            self.causal_mask[:, :, :T, :T_k] == 0, float("-inf")
        )

        if attention_mask is not None:
            scores = scores + attention_mask

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = attn_weights @ V
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, H)
        attn_output = self.out_proj(attn_output)

        return (
            attn_output,
            attn_weights if output_attentions else None,
            past_kv,
        )
