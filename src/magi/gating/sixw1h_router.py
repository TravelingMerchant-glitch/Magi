"""
SixW1HRouter — 6W1H routing logic for taxonomy candidate selection and axis bias.

Adapted from experiments/v003/src/core/sixw1h_router.py (2025-05).

This is NOT an attention module. It operates before attention runs, answering:
  "Which taxonomy nodes are eligible for this query, and what is the
   per-token taxonomy prior bias on attention scores?"

6W1H influences attention at two levels:

  Level 1 — Candidate selection (pre-attention):
    L2-dominant nodes only admitted if their L1 prerequisites are grounded.
      WHY / WHICH  require  WHAT + WHERE grounded
      WHO          requires  WHERE grounded
      HOW          requires  WHAT + WHEN grounded
    Combined with R/Y/G gate mask → final candidate set.

  Level 2 — Score bias (during attention):
    axis_ids [B, T] selects one column of attn_tensors per token:
      axis_bias[b, t, n] = node_attn_w[n, axis_ids[b, t]]
    Added to raw attention scores in AttributeGatedCrossAttention.

Integration: magi.gating.sixw1h_router
Used by: magi.model.modeling_hum_gpt (HumGPTLayer.forward)
"""

from __future__ import annotations

from typing import Set, Tuple

import numpy as np

# ── Axis constants ───────────────────────────────────────────────────────────

_6W1H_AXES = ["WHAT", "WHERE", "WHEN", "WHY", "WHO", "HOW", "WHICH"]
AXIS_TO_IDX: dict = {ax: i for i, ax in enumerate(_6W1H_AXES)}
IDX_TO_AXIS: dict = {i: ax for i, ax in enumerate(_6W1H_AXES)}

_L1_INDICES: Set[int] = {0, 1, 2}  # WHAT, WHERE, WHEN

# L2 axes and their required L1 prerequisites (index-based)
_L2_NODE_DEPS: dict[int, Tuple[int, ...]] = {
    3: (0, 1),  # WHY   ← WHAT + WHERE
    4: (1,),  # WHO   ← WHERE
    5: (0, 2),  # HOW   ← WHAT + WHEN
    6: (0, 1),  # WHICH ← WHAT + WHERE
}


class SixW1HRouter:
    """Stateless router. Call route() once per forward pass.

    Args to route():
      axis_ids    [B, T] int64 ndarray — axis index per token (0-6)
      node_attn_w [N, 7] float ndarray — pre-computed attn_tensors from taxonomy
      gate_mask   [N] bool ndarray — R/Y/G gate (True = open, from RYGGate)
      l1_grounded set[int] — which L1 axis indices {0,1,2} are confirmed
      doubt       float [0,1] — from signal bus, escalates L2 blocking

    Returns:
      cand_mask  [N] bool ndarray — nodes eligible for cross-attention
      axis_bias  [B, T, N] float ndarray — per-(token, node) score bias
    """

    def route(
        self,
        axis_ids: np.ndarray,  # [B, T] int64
        node_attn_w: np.ndarray,  # [N, 7] float
        gate_mask: np.ndarray,  # [N] bool
        l1_grounded: Set[int],
        doubt: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        N = node_attn_w.shape[0]

        # ── Candidate mask: gate + L1/L2 dependency ──────────────────────
        cand_mask = gate_mask.copy()

        dominant_axes = np.argmax(node_attn_w, axis=1)  # [N]

        for l2_idx, deps in _L2_NODE_DEPS.items():
            is_l2_node = dominant_axes == l2_idx  # [N] bool
            deps_met = all(d in l1_grounded for d in deps)

            # Doubt escalation
            if deps_met and doubt > 0.8:
                deps_met = False
            elif deps_met and doubt > 0.5:
                deps_met = len(l1_grounded) >= 2

            if not deps_met:
                cand_mask = cand_mask & ~is_l2_node

        # ── Axis bias: per-token, per-node score prior ───────────────────
        B, T = axis_ids.shape
        safe_ids = np.clip(axis_ids, 0, 6)  # [B, T]
        axis_bias = node_attn_w.T[safe_ids]  # [B, T, N]

        return cand_mask, axis_bias

    @staticmethod
    def default_axis_ids(B: int, T: int) -> np.ndarray:
        """All-WHAT (0) axis assignment — used with no pipeline routing."""
        return np.zeros((B, T), dtype=np.int64)

    @staticmethod
    def all_l1_grounded() -> Set[int]:
        """Open all L1 axes — used in pure generative mode."""
        return {0, 1, 2}

    @staticmethod
    def axis_ids_from_tags(
        tags: list,  # list of str like ["WHAT", "WHERE", ...]
    ) -> np.ndarray:
        """Convert string axis tags to index array [1, T]."""
        indices = [AXIS_TO_IDX.get(t, 0) for t in tags]
        return np.array([indices], dtype=np.int64)
