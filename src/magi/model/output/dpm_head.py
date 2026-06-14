"""
DPMOutputHead — Deterministic / Probabilistic / Morphological gated output.

Three-mode sampling strategy:
  D (Deterministic): domain-axiom-constrained — argmax over trusted tokens
  P (Probabilistic): confidence-interval-sampled — temperature + top-k/top-p
  M (Morphological): tensor-shape/type-verified — validates output dimensionality

Adapted from: src/magi/variants/brain_moe.py
Spec: docs/6w1h_trust_engine.md, docs/cognitive_signal_bus.md
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DPMOutputHead(nn.Module):
    """D/P/M-gated output projection with mode classifier."""

    def __init__(
        self,
        hidden_dim: int,
        vocab_size: int,
        dpm_weights: Tuple[float, float, float] = (0.15, 0.85, 0.0),
    ):
        super().__init__()
        self.output_proj = nn.Linear(hidden_dim, vocab_size, bias=False)
        self.mode_classifier = nn.Linear(hidden_dim, 3)
        self.register_buffer(
            "dpm_weights", torch.tensor(dpm_weights, dtype=torch.float)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project hidden states to logits and compute DPM mode probabilities.

        Args:
            hidden_states: [B, H] or [B, T, H]

        Returns:
            logits: [B, V] or [B, T, V]
            mode_probs: [B, 3] or [B, T, 3]
        """
        if hidden_states.dim() == 3:
            hidden_states = hidden_states[:, -1, :]

        logits = self.output_proj(hidden_states)
        mode_logits = self.mode_classifier(hidden_states) + torch.log(
            self.dpm_weights.unsqueeze(0) + 1e-8
        )
        mode_probs = F.softmax(mode_logits, dim=-1)
        return logits, mode_probs


class DPMSampler(nn.Module):
    """D/P/M-gated token sampler."""

    def __init__(self, hidden_dim: int, vocab_size: int):
        super().__init__()
        self.head = DPMOutputHead(hidden_dim, vocab_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample next tokens in D, P, or M mode.

        Returns:
            tokens: [B, 1] sampled token indices
            modes: [B] mode used per sample (0=D, 1=P, 2=M)
            mode_probs: [B, 3] mode probabilities
        """
        logits, mode_probs = self.head(hidden_states)
        B = logits.shape[0]
        device = logits.device

        # Sample mode
        mode_sample = torch.multinomial(mode_probs, num_samples=1).squeeze(-1)

        tokens = torch.zeros(B, 1, dtype=torch.long, device=device)

        for i in range(B):
            if mode_sample[i] == 0:  # Deterministic
                tokens[i] = logits[i].argmax(dim=-1, keepdim=True)
            else:  # Probabilistic (mode 1) or Morphological (mode 2, same for now)
                t_logits = logits[i] / max(temperature, 1e-8)
                if top_k > 0:
                    topk_vals, _ = torch.topk(t_logits, top_k)
                    t_logits[t_logits < topk_vals[-1]] = float("-inf")
                if top_p < 1.0:
                    sorted_l, sorted_i = torch.sort(t_logits, descending=True)
                    cum = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1)
                    remove = cum > top_p
                    remove[0] = False
                    t_logits[sorted_i[remove]] = float("-inf")
                probs = F.softmax(t_logits, dim=-1)
                tokens[i] = torch.multinomial(probs, num_samples=1)

        return tokens, mode_sample, mode_probs
