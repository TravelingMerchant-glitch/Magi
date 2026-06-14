"""
ConsolidationLoop — teacher-student replay training.

During sleep phases, replay episodes from the buffer through the model
with a consistency loss: the model's current output should match the
stored hidden states from the original episode.

Spec: docs/curriculum.md (sleep phase scheduling)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConsolidationLoop(nn.Module):
    """Teacher-student consolidation via replay buffer.

    Args:
        model: The HumGPTModel being trained.
        hidden_dim: Model hidden dimension.
        consistency_weight: Weight for hidden state consistency loss.
    """

    def __init__(
        self,
        model: nn.Module,
        hidden_dim: int = 256,
        consistency_weight: float = 0.5,
    ):
        super().__init__()
        self.model = model
        self.hidden_dim = hidden_dim
        self.consistency_weight = consistency_weight

    def step(
        self, batch: dict
    ) -> float:
        """One consolidation step. Returns loss value.

        Forwards the replay batch through the model and computes
        consistency loss against stored hidden states.
        """
        input_ids = batch.get("input_ids")
        stored_hidden = batch.get("hidden_states")

        if input_ids is None:
            return 0.0

        with torch.no_grad():
            # Forward with no labels — just get hidden states
            outputs = self.model(input_ids)
            current_hidden = outputs.last_hidden_state

        if stored_hidden is not None and current_hidden is not None:
            # Consistency: current representation should match stored
            curr = current_hidden.mean(dim=1)  # [B, H]
            stored = stored_hidden[:, : curr.shape[-1]]  # align dims
            consistency_loss = F.mse_loss(curr, stored)
        else:
            consistency_loss = torch.tensor(0.0)

        return consistency_loss.item()

    def extract_schema(self, batch: dict) -> Optional[torch.Tensor]:
        """Extract schema from a NREM replay batch.

        Placeholder for VAE-based schema extraction (Phase X, C7).
        Currently returns the mean hidden state as a simple schema prototype.
        """
        hidden = batch.get("hidden_states")
        if hidden is None:
            return None
        return hidden.mean(dim=0)  # [H] prototype vector
