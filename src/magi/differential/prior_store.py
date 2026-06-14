"""
PriorStore — belief state buffer per compartment.

Stores prior hidden state representations for each compartment.
Used by SurpriseTracker to compute prediction error: |current − prior|.

Spec: docs/differential_mode.md
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


class PriorStore(nn.Module):
    """Stores prior belief states for predictive coding.

    Each compartment maintains an EMA-smoothed prior representation.
    Surprise is computed as the L2 distance between current output and prior.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        n_compartments: int = 9,
        ema_decay: float = 0.95,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_compartments = n_compartments
        self.ema_decay = ema_decay

        # Per-compartment prior buffers (EMA-smoothed)
        self.register_buffer(
            "priors", torch.zeros(n_compartments, hidden_dim)
        )
        self.register_buffer(
            "prior_counts", torch.zeros(n_compartments)
        )
        self.register_buffer(
            "initialized", torch.zeros(n_compartments, dtype=torch.bool)
        )

    def update(
        self,
        compartment_idx: int,
        hidden_state: torch.Tensor,
    ) -> None:
        """Update prior for a compartment with EMA smoothing.

        Args:
            compartment_idx: Index of compartment (0-8).
            hidden_state: [B, H] or [H] current hidden state.
        """
        with torch.no_grad():
            if hidden_state.dim() > 1:
                hidden_state = hidden_state.mean(dim=0)
            hidden_state = hidden_state[: self.hidden_dim]

            if not self.initialized[compartment_idx]:
                self.priors[compartment_idx] = hidden_state
                self.initialized[compartment_idx] = True
            else:
                self.priors[compartment_idx] = (
                    self.ema_decay * self.priors[compartment_idx]
                    + (1 - self.ema_decay) * hidden_state
                )
            self.prior_counts[compartment_idx] += 1

    def retrieve(self, compartment_idx: int) -> torch.Tensor:
        """Get the current prior for a compartment."""
        return self.priors[compartment_idx]

    def retrieve_all(self) -> torch.Tensor:
        """Get all compartment priors [C, H]."""
        return self.priors

    def reset(self, compartment_idx: Optional[int] = None) -> None:
        """Reset priors for one or all compartments."""
        if compartment_idx is not None:
            self.priors[compartment_idx] = 0.0
            self.initialized[compartment_idx] = False
            self.prior_counts[compartment_idx] = 0
        else:
            self.priors.zero_()
            self.initialized.zero_()
            self.prior_counts.zero_()
