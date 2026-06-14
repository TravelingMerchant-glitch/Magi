"""
EpisodicStore — FAISS-backed pattern memory with trust metadata.

Stores (key, value, trust_weight, axis_tag) tuples from forward passes.
Retrieves top-k patterns by cosine similarity for replay consolidation.

Spec: docs/curriculum.md, docs/blueprint.md
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class EpisodicStore(nn.Module):
    """Vector store for episodic patterns with trust-tagged retrieval.

    Args:
        hidden_dim: Dimensionality of key/value vectors.
        capacity: Maximum number of stored patterns.
    """

    def __init__(self, hidden_dim: int, capacity: int = 10000):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.capacity = capacity

        self.register_buffer(
            "keys", torch.randn(capacity, hidden_dim) * 0.01
        )
        self.register_buffer(
            "values", torch.randn(capacity, hidden_dim) * 0.01
        )
        self.register_buffer("trust_weights", torch.zeros(capacity))
        self.register_buffer("axis_tags", torch.zeros(capacity, dtype=torch.long))
        self.register_buffer("usage_counts", torch.zeros(capacity))
        self.register_buffer("surprise_scores", torch.zeros(capacity))

        self.next_idx = 0
        self.num_stored = 0

    def store(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        trust_weight: float = 0.5,
        axis_tag: int = 0,
        surprise: float = 0.0,
    ) -> int:
        """Store a pattern. Returns the index where it was stored."""
        with torch.no_grad():
            idx = self.next_idx % self.capacity
            # Handle batched input — take mean
            k = key.detach().mean(dim=0) if key.dim() > 1 else key.detach()
            v = value.detach().mean(dim=0) if value.dim() > 1 else value.detach()
            # Pad/truncate to hidden_dim
            if k.shape[-1] < self.hidden_dim:
                k = F.pad(k, (0, self.hidden_dim - k.shape[-1]))
            else:
                k = k[..., :self.hidden_dim]
            if v.shape[-1] < self.hidden_dim:
                v = F.pad(v, (0, self.hidden_dim - v.shape[-1]))
            else:
                v = v[..., :self.hidden_dim]

            self.keys[idx] = k
            self.values[idx] = v
            self.trust_weights[idx] = trust_weight
            self.axis_tags[idx] = axis_tag
            self.surprise_scores[idx] = surprise
            self.usage_counts[idx] += 1
            self.next_idx += 1
            self.num_stored = min(self.num_stored + 1, self.capacity)
        return idx

    def retrieve(
        self,
        query: torch.Tensor,
        top_k: int = 5,
        min_trust: float = 0.0,
        axis_filter: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Retrieve top-k patterns by cosine similarity.

        Args:
            query: [B, H] or [H] query vector.
            top_k: Number of patterns to return.
            min_trust: Minimum trust weight for retrieved patterns.
            axis_filter: Only return patterns with this axis tag (None = all).

        Returns:
            retrieved: [B, K, H] or [K, H] retrieved values.
            scores: [B, K] or [K] similarity scores.
            indices: [B, K] or [K] store indices.
        """
        batched = query.dim() == 2
        if not batched:
            query = query.unsqueeze(0)

        B = query.shape[0]
        n_available = min(self.num_stored, self.capacity)
        if n_available == 0:
            return (
                torch.zeros(B, top_k, self.hidden_dim),
                torch.zeros(B, top_k),
                torch.zeros(B, top_k, dtype=torch.long),
            )

        keys = self.keys[:n_available]  # [N, H]
        scores = F.cosine_similarity(
            query.unsqueeze(1), keys.unsqueeze(0), dim=-1
        )  # [B, N]

        # Trust filter
        if min_trust > 0:
            trust_mask = self.trust_weights[:n_available] >= min_trust
            scores = scores * trust_mask.float().unsqueeze(0)

        # Axis filter
        if axis_filter is not None:
            axis_mask = self.axis_tags[:n_available] == axis_filter
            scores = scores * axis_mask.float().unsqueeze(0)

        k = min(top_k, n_available)
        topk_scores, topk_idx = torch.topk(scores, k, dim=-1)

        retrieved = self.values[topk_idx]  # [B, K, H]

        if not batched:
            retrieved = retrieved.squeeze(0)
            topk_scores = topk_scores.squeeze(0)
            topk_idx = topk_idx.squeeze(0)

        return retrieved, topk_scores, topk_idx

    def get_high_surprise(self, threshold: float = 0.5) -> List[int]:
        """Return indices of patterns with surprise above threshold."""
        if self.num_stored == 0:
            return []
        n = min(self.num_stored, self.capacity)
        return (self.surprise_scores[:n] > threshold).nonzero(as_tuple=True)[0].tolist()
