"""
ThalamicRelay — Diencephalon: sensory relay, priority gating, homeostatic drives,
doubt computation.

Adapted from: src/magi/variants/brain_moe.py (originally legacy/src_000)

Primary axis: WHAT (L0 — gate)
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from magi.model.compartments.base import BaseCompartment, CompartmentOutput
from magi.types import AxisID, CompartmentID


class ThalamicRelay(BaseCompartment):
    """Sensory relay: receives compartment outputs, computes priority weights."""

    compartment_id = CompartmentID.THALAMUS
    primary_axis = AxisID.WHAT
    curriculum_level = 0

    def __init__(self, hidden_dim: int, n_compartments: int = 9):
        super().__init__(hidden_dim)
        self.n_compartments = n_compartments
        self.priority_proj = nn.Linear(hidden_dim, n_compartments)
        self.homeostatic_drives = nn.Parameter(torch.ones(n_compartments) * 0.5)

    def compute_doubt(
        self,
        token_confidence: float,
        doubt_baseline: float = 0.5,
    ) -> float:
        """Blend domain baseline with current token confidence."""
        return 0.7 * doubt_baseline + 0.3 * (1.0 - token_confidence)

    def forward(
        self,
        compartment_outputs: Dict[CompartmentID, CompartmentOutput],
        **kwargs,
    ) -> CompartmentOutput:
        # Collect mean representations from all active compartments
        tensors = []
        full_reps = []  # [B, H] per compartment for priority projection
        for comp_id, output in compartment_outputs.items():
            hs = output.hidden_states
            rep = hs.mean(dim=(1, 2)) if hs.dim() == 3 else hs.mean(dim=0)
            tensors.append(rep)
            # Full hidden representation for priority projection
            full_rep = hs.mean(dim=1) if hs.dim() == 3 else hs  # [B, H]
            full_reps.append(full_rep)

        if not tensors:
            return CompartmentOutput(
                hidden_states=torch.ones(1, self.hidden_dim),
            )

        stacked = torch.stack(tensors, dim=-1)  # [B, n_active]
        n_active = stacked.shape[-1]

        # Project each compartment's full hidden state, then pool projections
        all_proj = torch.stack(
            [self.priority_proj(rep) for rep in full_reps], dim=0
        )  # [n_active, B, n_compartments]
        mean_proj = all_proj.mean(dim=0).mean(dim=0)  # [n_compartments]
        priorities = torch.sigmoid(
            mean_proj[:n_active] + self.homeostatic_drives[:n_active]
        )

        return CompartmentOutput(
            hidden_states=priorities.unsqueeze(0),
            metadata={"priorities": priorities.tolist(), "n_active": n_active},
        )
