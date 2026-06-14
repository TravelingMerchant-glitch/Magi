"""
TrustUpdater — EMA trust weight update per compartment from surprise signal.

Implements the trust update formula:
  W_a(t+1) = λ · W_a(t) + α · σ(t)
where λ is the decay factor, α is the learning rate, and σ is the
current trust signal (inverse of surprise).

Spec: docs/differential_mode.md, docs/6w1h_trust_engine.md
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


class TrustUpdater(nn.Module):
    """Per-compartment trust weight tracking with EMA updates.

    Args:
        n_compartments: Number of compartments to track.
        trust_lambda: Decay factor for weight accumulation.
        trust_alpha: Learning rate for trust updates.
        green_threshold: Above this, compartment is GREEN.
        yellow_threshold: Below this, compartment is RED.
    """

    def __init__(
        self,
        n_compartments: int = 9,
        trust_lambda: float = 0.90,
        trust_alpha: float = 0.35,
        green_threshold: float = 0.65,
        yellow_threshold: float = 0.35,
    ):
        super().__init__()
        self.n_compartments = n_compartments
        self.trust_lambda = trust_lambda
        self.trust_alpha = trust_alpha
        self.green_threshold = green_threshold
        self.yellow_threshold = yellow_threshold

        # Per-compartment trust weights
        self.register_buffer(
            "trust_weights", torch.ones(n_compartments) * 0.5
        )
        self.register_buffer("update_counts", torch.zeros(n_compartments))

    def update(
        self,
        surprise: torch.Tensor,
        compartment_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Update trust weights from surprise signal.

        Formula: W_new = λ · W_old + α · (1 − surprise)
        Trust is inverse of surprise — high surprise reduces trust.

        Args:
            surprise: scalar or [C] surprise per compartment.
            compartment_mask: [C] which compartments were active.

        Returns:
            Updated trust weights [C].
        """
        # Trust signal = 1 - surprise (capped at 0)
        trust_signal = torch.clamp(1.0 - surprise, 0.0, 1.0)

        # Apply decay and update
        new_weights = (
            self.trust_lambda * self.trust_weights
            + self.trust_alpha * trust_signal
        )
        new_weights = torch.clamp(new_weights, 0.0, 1.0)

        # Only update active compartments
        if compartment_mask is not None:
            self.trust_weights = torch.where(
                compartment_mask.bool(), new_weights, self.trust_weights
            )
            self.update_counts += compartment_mask.float()
        else:
            self.trust_weights = new_weights
            self.update_counts += 1

        return self.trust_weights

    def get_gate_status(self, compartment_idx: int) -> str:
        """Get G/Y/R gate status for a compartment."""
        w = self.trust_weights[compartment_idx].item()
        if w >= self.green_threshold:
            return "GREEN"
        elif w >= self.yellow_threshold:
            return "YELLOW"
        return "RED"

    def get_trust_vector(self) -> torch.Tensor:
        return self.trust_weights

    def get_gate_summary(self) -> Dict[str, int]:
        """Count compartments in each gate state."""
        green = (self.trust_weights >= self.green_threshold).sum().item()
        red = (self.trust_weights < self.yellow_threshold).sum().item()
        yellow = self.n_compartments - green - red
        return {"GREEN": green, "YELLOW": yellow, "RED": red}
