"""
CerebellarExpert — Refinement and smoothing. Fast balance loop.
HOW (refine) — post-processes motor bus output.

Adapted from: src/magi/variants/brain_moe.py (originally legacy/src_000)

Primary axis: HOW (L2 — refinement)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from magi.model.compartments.base import BaseCompartment, CompartmentOutput
from magi.types import AxisID, CompartmentID


class CerebellarExpert(BaseCompartment):
    """Refinement/smoothing module. Post-processes fused representations."""

    compartment_id = CompartmentID.CEREBELLAR
    primary_axis = AxisID.HOW
    curriculum_level = 3

    def __init__(self, hidden_dim: int):
        super().__init__(hidden_dim)
        self.smoother = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        **kwargs,
    ) -> CompartmentOutput:
        if hidden_states.dim() == 2:
            hidden_states = hidden_states.unsqueeze(1)
        return CompartmentOutput(
            hidden_states=self.norm(hidden_states + self.smoother(hidden_states)),
        )
