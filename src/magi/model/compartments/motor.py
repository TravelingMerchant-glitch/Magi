"""
MotorSignalBus — Fuse compartment outputs into a final representation.
HOW (execute) — weighted fusion with limbic urgency modulation.

Adapted from: src/magi/variants/brain_moe.py (originally legacy/src_000)

Primary axis: HOW (L4 — execution)
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from magi.model.compartments.base import BaseCompartment, CompartmentOutput
from magi.types import AxisID, CompartmentID


class MotorSignalBus(BaseCompartment):
    """Combines proposals from active compartments into a final action."""

    compartment_id = CompartmentID.MOTOR_BUS
    primary_axis = AxisID.HOW
    curriculum_level = 4

    def __init__(self, hidden_dim: int, n_compartments: int = 9):
        super().__init__(hidden_dim)
        # Fuse via MLP on mean-pooled representation (handles dynamic n_active)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.balance_correction: torch.Tensor | None = None

    def forward(
        self,
        compartment_outputs: Dict[CompartmentID, CompartmentOutput],
        priorities: torch.Tensor | None = None,
        limbic_signals: Dict[str, torch.Tensor] | None = None,
        **kwargs,
    ) -> CompartmentOutput:
        tensors = []
        for comp_id, output in compartment_outputs.items():
            hs = output.hidden_states
            rep = hs.mean(dim=1) if hs.dim() == 3 else hs  # [B, H]
            tensors.append(rep)

        if not tensors:
            raise ValueError("No compartment outputs to fuse")

        stacked = torch.stack(tensors, dim=-1)  # [B, H, n_active]
        # Priority-weighted fusion (uses Thalamus priorities if available)
        if priorities is not None and priorities.numel() == stacked.shape[-1]:
            # Squeeze to 1D, then broadcast to match stacked
            p = priorities.reshape(-1)  # [n_active]
            weights = torch.softmax(p, dim=0).view(1, 1, -1)  # [1, 1, n_active]
            weighted = (stacked * weights).sum(dim=-1)  # [B, H]
        else:
            weighted = stacked.mean(dim=-1)  # [B, H] fallback
        fused = self.fusion(weighted)  # [B, H]

        # Limbic urgency modulation
        if limbic_signals and "urgency" in limbic_signals:
            urgency = limbic_signals["urgency"]
            if urgency.dim() == 0:
                urgency = urgency.unsqueeze(0)
            fused = fused * (1.0 + urgency.unsqueeze(-1) * 0.1)

        # Fast balance correction (from CerebellarExpert)
        if self.balance_correction is not None:
            fused = fused + self.balance_correction

        return CompartmentOutput(
            hidden_states=self.norm(fused),
            metadata={"n_fused": len(tensors)},
        )
