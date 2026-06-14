"""
SurpriseTracker — prediction error computation.

Computes surprise = |current_hidden − prior_hidden| per compartment.
High surprise triggers trust re-evaluation and gates L2 access.

Surprise formula: S = ||h_current - h_prior||_2 / sqrt(H)

Spec: docs/differential_mode.md
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class SurpriseTracker(nn.Module):
    """Tracks prediction error between current output and stored priors.

    Args:
        hidden_dim: Model hidden dimension.
        surprise_threshold: Above this, trust is downgraded.
        ema_alpha: Smoothing factor for surprise EMA.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        surprise_threshold: float = 0.3,
        ema_alpha: float = 0.15,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.surprise_threshold = surprise_threshold
        self.ema_alpha = ema_alpha

        self.register_buffer("surprise_ema", torch.tensor(0.0))
        self.register_buffer("surprise_history", torch.zeros(100))
        self._hist_idx = 0

    def compute(
        self,
        current_hidden: torch.Tensor,
        prior_hidden: torch.Tensor,
    ) -> torch.Tensor:
        """Compute normalized surprise between current and prior.

        Args:
            current_hidden: [B, H] or [B, T, H] current hidden states.
            prior_hidden: [B, H] or [H] prior hidden states.

        Returns:
            surprise: scalar surprise value.
        """
        # Mean over batch and sequence
        if current_hidden.dim() == 3:
            current_hidden = current_hidden.mean(dim=(0, 1))
        elif current_hidden.dim() == 2:
            current_hidden = current_hidden.mean(dim=0)

        if prior_hidden.dim() == 2:
            prior_hidden = prior_hidden.mean(dim=0)

        # Align dimensions
        min_dim = min(current_hidden.shape[-1], prior_hidden.shape[-1])
        curr = current_hidden[..., :min_dim]
        prior = prior_hidden[..., :min_dim]

        # Normalized L2 distance
        surprise = torch.norm(curr - prior) / (min_dim ** 0.5)

        # EMA update
        self.surprise_ema = (
            (1 - self.ema_alpha) * self.surprise_ema
            + self.ema_alpha * surprise
        )

        # Rolling history
        idx = self._hist_idx % 100
        self.surprise_history[idx] = surprise
        self._hist_idx += 1

        return surprise

    def is_surprising(self) -> bool:
        """Is the current EMA surprise above threshold?"""
        return self.surprise_ema > self.surprise_threshold

    def recent_mean(self, n: int = 10) -> float:
        """Mean surprise over the last n steps."""
        effective_n = min(n, self._hist_idx, 100)
        if effective_n == 0:
            return 0.0
        return self.surprise_history[:effective_n].mean().item()
