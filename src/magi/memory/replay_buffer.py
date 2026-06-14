"""
ReplayBuffer — REM/NREM prioritized replay buffer.

REM-like replay: high-temperature sampling, creative association between patterns.
NREM-like replay: low-temperature sampling, schema extraction from repeated patterns.

Priority is based on surprise score — surprising patterns are replayed more often.

Spec: docs/curriculum.md, docs/differential_mode.md
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class ReplayBuffer(nn.Module):
    """Prioritized replay buffer with REM/NREM sampling modes.

    Args:
        capacity: Maximum number of stored episodes.
        hidden_dim: Dimensionality of stored hidden states.
    """

    def __init__(self, capacity: int = 1000, hidden_dim: int = 256):
        super().__init__()
        self.capacity = capacity
        self.hidden_dim = hidden_dim

        # Ring buffers
        self.register_buffer(
            "inputs", torch.zeros(capacity, 512, dtype=torch.long)
        )
        self.register_buffer(
            "hidden_states", torch.zeros(capacity, hidden_dim)
        )
        self.register_buffer("tags", torch.zeros(capacity, 512, dtype=torch.long))
        self.register_buffer("losses", torch.zeros(capacity))
        self.register_buffer("surprise", torch.zeros(capacity))

        self.next_idx = 0
        self.num_stored = 0

    def store(
        self,
        inputs: torch.Tensor,
        hidden_states: Optional[torch.Tensor] = None,
        tags: Optional[torch.Tensor] = None,
        loss: float = 0.0,
        surprise_val: float = 0.0,
    ) -> None:
        """Store an episode in the replay buffer."""
        with torch.no_grad():
            idx = self.next_idx % self.capacity
            # Store inputs (truncate/pad to 512)
            seq = inputs.detach().squeeze()
            if seq.dim() == 1:
                t_len = min(seq.shape[0], 512)
                self.inputs[idx, :t_len] = seq[:t_len]

            if hidden_states is not None:
                hs = hidden_states.detach().squeeze()
                if hs.dim() > 1:
                    hs = hs.mean(dim=0)
                h_len = min(hs.shape[0], self.hidden_dim)
                self.hidden_states[idx, :h_len] = hs[:h_len]

            if tags is not None:
                t = tags.detach().squeeze()
                if t.dim() == 1:
                    tl = min(t.shape[0], 512)
                    self.tags[idx, :tl] = t[:tl]

            self.losses[idx] = loss
            self.surprise[idx] = surprise_val
            self.next_idx += 1
            self.num_stored = min(self.num_stored + 1, self.capacity)

    def sample_rem(
        self, batch_size: int, temperature: float = 0.8
    ) -> Dict[str, torch.Tensor]:
        """Sample a batch using REM-like (high-temperature, creative) replay.

        High surprise patterns are prioritized — they represent "interesting" episodes.
        """
        return self._sample(batch_size, temperature, prioritize_surprise=True)

    def sample_nrem(
        self, batch_size: int, temperature: float = 0.2
    ) -> Dict[str, torch.Tensor]:
        """Sample a batch using NREM-like (low-temperature, schema) replay.

        Low-loss patterns are prioritized — they represent "consolidated" knowledge.
        """
        return self._sample(batch_size, temperature, prioritize_surprise=False)

    def _sample(
        self, batch_size: int, temperature: float, prioritize_surprise: bool
    ) -> Dict[str, torch.Tensor]:
        """Internal sampling with configurable priority."""
        n = min(self.num_stored, self.capacity)
        if n == 0:
            return {
                "input_ids": torch.zeros(batch_size, 1, dtype=torch.long),
                "hidden_states": torch.zeros(batch_size, self.hidden_dim),
            }

        # Priority: surprise (REM) or inverse loss (NREM)
        if prioritize_surprise:
            priority = self.surprise[:n].clone()
        else:
            priority = 1.0 / (self.losses[:n].clone() + 1e-8)

        priority = priority / (priority.sum() + 1e-8)
        priority = torch.softmax(priority / max(temperature, 1e-8), dim=0)

        indices = torch.multinomial(
            priority, min(batch_size, n), replacement=True
        )

        return {
            "input_ids": self.inputs[indices],
            "hidden_states": self.hidden_states[indices],
            "tags": self.tags[indices],
            "indices": indices,
        }
