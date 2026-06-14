"""
BrainstemExpert — Autonomic regulation: positional encoding, epoch embedding,
temperature, dropout scheduling, circadian phase.

Adapted from: src/magi/variants/brain_moe.py (originally legacy/src_000)

Primary axis: (autonomic — always active, L0)
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn

from magi.model.compartments.base import BaseCompartment, CompartmentOutput
from magi.types import AxisID, CompartmentID


class BrainstemExpert(BaseCompartment):
    """Autonomic life-support: positional encoding, epoch embedding, temperature."""

    compartment_id = CompartmentID.BRAINSTEM
    primary_axis = AxisID.WHAT  # Autonomic baseline — identity anchor
    curriculum_level = 0

    def __init__(
        self,
        hidden_dim: int,
        max_seq_len: int = 512,
        n_epochs: int = 13,
        cycle_hz: float = 40.0,
    ):
        super().__init__(hidden_dim)
        self.pos_embedding = nn.Embedding(max_seq_len, hidden_dim)
        self.epoch_embedding = nn.Embedding(n_epochs, hidden_dim)
        self.base_temperature = nn.Parameter(torch.tensor(0.7))
        self.dropout_scheduler = nn.Parameter(torch.tensor(0.1))
        self.cycle_hz = cycle_hz
        self.circadian_phase = 0.0

    def forward(
        self,
        hidden_states: torch.Tensor,
        epoch_idx: int = 0,
        **kwargs,
    ) -> CompartmentOutput:
        B, T, H = hidden_states.shape
        device = hidden_states.device

        positions = torch.arange(T, device=device).unsqueeze(0)
        pos_emb = self.pos_embedding(positions)
        epoch_emb = self.epoch_embedding(
            torch.tensor([epoch_idx], device=device)
        ).unsqueeze(1)

        temp = torch.sigmoid(self.base_temperature) * 2.0
        drop = torch.sigmoid(self.dropout_scheduler) * 0.5

        # Circadian drift
        self.circadian_phase = (
            self.circadian_phase + 1.0 / (3600 * self.cycle_hz)
        ) % 1.0
        arousal = 0.5 + 0.4 * math.sin(self.circadian_phase * 2 * math.pi)

        return CompartmentOutput(
            hidden_states=hidden_states + pos_emb + epoch_emb,
            metadata={
                "temperature": temp.item(),
                "dropout": drop.item(),
                "arousal": arousal,
                "circadian_phase": self.circadian_phase,
            },
        )
