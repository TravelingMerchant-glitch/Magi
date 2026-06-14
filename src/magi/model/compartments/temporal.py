"""
TemporalExpert — Long-term memory: pattern store and retrieval.
WHEN → V vectors, episodic index.

Adapted from: src/magi/variants/brain_moe.py (originally legacy/src_000)

Primary axis: WHEN (L1)
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from magi.model.compartments.base import BaseCompartment, CompartmentOutput
from magi.types import AxisID, CompartmentID


class TemporalExpert(BaseCompartment):
    """Pattern store and retrieval using cosine-similarity vector lookup."""

    compartment_id = CompartmentID.TEMPORAL
    primary_axis = AxisID.WHEN
    curriculum_level = 1

    def __init__(self, hidden_dim: int, pattern_store_size: int = 10000):
        super().__init__(hidden_dim)
        self.max_patterns = pattern_store_size
        self.register_buffer(
            "pattern_keys", torch.randn(pattern_store_size, hidden_dim) * 0.01
        )
        self.register_buffer(
            "pattern_values", torch.randn(pattern_store_size, hidden_dim) * 0.01
        )
        self.register_buffer("pattern_usage", torch.zeros(pattern_store_size))
        self.next_idx = 0
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def store(self, key: torch.Tensor, value: torch.Tensor) -> None:
        """Store a new pattern in the episodic memory."""
        with torch.no_grad():
            idx = self.next_idx % self.max_patterns
            self.pattern_keys[idx] = key.detach().squeeze()
            self.pattern_values[idx] = value.detach().squeeze()
            self.pattern_usage[idx] += 1
            self.next_idx += 1

    def retrieve(
        self, query: torch.Tensor, top_k: int = 5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Retrieve top-k patterns given a query."""
        q = self.query_proj(query)  # [B, H]
        scores = F.cosine_similarity(
            q.unsqueeze(1), self.pattern_keys.unsqueeze(0), dim=-1
        )  # [B, N]
        topk_scores, topk_idx = torch.topk(
            scores, min(top_k, self.max_patterns), dim=-1
        )
        retrieved = self.pattern_values[topk_idx]  # [B, K, H]
        return retrieved, topk_scores

    def forward(
        self,
        hidden_states: torch.Tensor,
        **kwargs,
    ) -> CompartmentOutput:
        B, T, H = hidden_states.shape
        query = hidden_states[:, -1, :]  # last token as query
        retrieved, scores = self.retrieve(query, top_k=5)
        memory = retrieved.mean(dim=1).unsqueeze(1).expand(-1, T, -1)

        return CompartmentOutput(
            hidden_states=self.norm(hidden_states + memory * 0.1),
            metadata={"topk_scores": scores[:, :3].tolist()},
        )
