"""
OccipitalExpert — Token embedding and input projection. WHAT/WHO → Q vectors.

Adapted from: src/magi/variants/brain_moe.py (originally legacy/src_000)

Primary axis: WHAT (L0)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from magi.model.compartments.base import BaseCompartment, CompartmentOutput
from magi.types import AxisID, CompartmentID


class OccipitalExpert(BaseCompartment):
    """Input encoding: token embedding + low-level feature extraction."""

    compartment_id = CompartmentID.OCCIPITAL
    primary_axis = AxisID.WHAT
    curriculum_level = 0

    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int):
        super().__init__(hidden_dim)
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.proj = (
            nn.Linear(embed_dim, hidden_dim)
            if embed_dim != hidden_dim
            else nn.Identity()
        )

    def forward(
        self,
        token_ids: torch.Tensor,
        **kwargs,
    ) -> CompartmentOutput:
        embedded = self.proj(self.token_embedding(token_ids))
        return CompartmentOutput(hidden_states=embedded)
