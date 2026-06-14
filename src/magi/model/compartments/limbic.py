"""
LimbicExpert — Emotional modulation: valence, arousal, urgency.
WHY → emotional weighting.

Adapted from: src/magi/variants/brain_moe.py (originally legacy/src_000)

Primary axis: WHY (L2 — gated by WHAT + WHERE)
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from magi.model.compartments.base import BaseCompartment, CompartmentOutput
from magi.types import AxisID, CompartmentID


class LimbicExpert(BaseCompartment):
    """Emotional weighting: produces valence/arousal/urgency signals."""

    compartment_id = CompartmentID.LIMBIC
    primary_axis = AxisID.WHY
    curriculum_level = 2

    def __init__(self, hidden_dim: int):
        super().__init__(hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, 3)  # → valence, arousal, urgency

    def forward(
        self,
        hidden_states: torch.Tensor,
        **kwargs,
    ) -> CompartmentOutput:
        rep = hidden_states.mean(dim=1) if hidden_states.dim() == 3 else hidden_states
        vau = torch.sigmoid(self.value_proj(rep))  # [B, 3]

        return CompartmentOutput(
            hidden_states=hidden_states,
            metadata={
                "valence": vau[:, 0].mean().item(),
                "arousal": vau[:, 1].mean().item(),
                "urgency": vau[:, 2].mean().item(),
            },
        )
