"""
Gate Logic — R/Y/G state computation per node with PTSD/PSD tracking.

Adapted from experiments/v003/src/core/gate_logic.py (2025-05).

Gate Formula:
  GREEN:  confidence >= 0.70 AND ptsd_weight < 0.30
  RED:    confidence < 0.40 OR ptsd_weight >= 0.50
  YELLOW: everything else (transitional state)

PTSD Override: ptsd_weight >= 0.50 → RED (even if confidence high)
  This is the safety memory — a node that has failed repeatedly is
  blocked regardless of current confidence.

PTSDTracker maintains per-node failure/success counters with decay,
providing persistent safety memory across sessions.

Integration: magi.gating.gate_logic
Used by: magi.gating.ryg_gate (gate color computation),
         magi.model.modeling_hum_gpt (training-time gate updates)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional


class GateState(Enum):
    """Gate states with semantic meaning."""

    RED = "R"  # BLOCKED - dependencies not met, cannot proceed
    YELLOW = "Y"  # PREPARING - partial completion, coaching needed
    GREEN = "G"  # READY - all dependencies met, action allowed


@dataclass
class NodeGate:
    """Gate state for a single node."""

    node_id: str
    state: GateState
    confidence: float
    ptsd_weight: float
    reason: str
    coaching_needed: bool = False


class GateLogic:
    """Implements R/Y/G gate computation per node.

    Gate Formula:
      GREEN:  confidence >= 0.70 AND ptsd_weight < 0.30
      RED:    confidence < 0.40 OR ptsd_weight >= 0.50
      YELLOW: everything else (transitional state)

    PTSD Override: ptsd_weight >= 0.50 → RED regardless of confidence.
    """

    def __init__(self, taxonomy_nodes: Optional[Dict[str, Dict]] = None):
        self.nodes = taxonomy_nodes or {}
        self.gate_cache: Dict[str, NodeGate] = {}

        # Thresholds from design
        self.GREEN_CONFIDENCE = 0.70
        self.RED_CONFIDENCE = 0.40
        self.PTSD_RED_THRESHOLD = 0.50
        self.PTSD_YELLOW_THRESHOLD = 0.30

    def compute_gate(
        self,
        node_id: str,
        confidence: float,
        ptsd_weight: float,
        context: Optional[Dict] = None,
    ) -> NodeGate:
        """Compute gate state for a node.

        Args:
            node_id: Node identifier.
            confidence: Current confidence in node activation (0-1).
            ptsd_weight: PTSD weight (failed path memory) (0-1).
            context: Optional context for gate computation.

        Returns:
            NodeGate with computed state.
        """
        # PTSD override (safety memory blocks)
        if ptsd_weight >= self.PTSD_RED_THRESHOLD:
            return NodeGate(
                node_id=node_id,
                state=GateState.RED,
                confidence=confidence,
                ptsd_weight=ptsd_weight,
                reason=f"PTSD override: weight={ptsd_weight:.2f} >= {self.PTSD_RED_THRESHOLD}",
                coaching_needed=True,
            )

        # GREEN gate (ready to proceed)
        if (
            confidence >= self.GREEN_CONFIDENCE
            and ptsd_weight < self.PTSD_YELLOW_THRESHOLD
        ):
            return NodeGate(
                node_id=node_id,
                state=GateState.GREEN,
                confidence=confidence,
                ptsd_weight=ptsd_weight,
                reason=f"All dependencies met: conf={confidence:.2f}, ptsd={ptsd_weight:.2f}",
                coaching_needed=False,
            )

        # RED gate (blocked)
        if confidence < self.RED_CONFIDENCE:
            return NodeGate(
                node_id=node_id,
                state=GateState.RED,
                confidence=confidence,
                ptsd_weight=ptsd_weight,
                reason=f"Insufficient confidence: {confidence:.2f} < {self.RED_CONFIDENCE}",
                coaching_needed=True,
            )

        # YELLOW gate (transitional, coaching)
        return NodeGate(
            node_id=node_id,
            state=GateState.YELLOW,
            confidence=confidence,
            ptsd_weight=ptsd_weight,
            reason=f"Partial completion: conf={confidence:.2f}, ptsd={ptsd_weight:.2f}",
            coaching_needed=True,
        )

    def compute_multi_node_gates(
        self,
        activations: Dict[str, float],
        ptsd_weights: Dict[str, float],
    ) -> List[NodeGate]:
        """Compute gates for multiple nodes.

        Args:
            activations: {node_id: confidence}.
            ptsd_weights: {node_id: ptsd_weight}.

        Returns:
            List of NodeGate objects.
        """
        gates = []
        for node_id, confidence in activations.items():
            ptsd = ptsd_weights.get(node_id, 0.0)
            gate = self.compute_gate(node_id, confidence, ptsd)
            gates.append(gate)
        return gates

    def filter_green_nodes(self, gates: List[NodeGate]) -> List[str]:
        """Return only GREEN node IDs (ready for attention)."""
        return [g.node_id for g in gates if g.state == GateState.GREEN]

    def get_coaching_nodes(self, gates: List[NodeGate]) -> List[NodeGate]:
        """Return nodes that need coaching (RED/YELLOW)."""
        return [g for g in gates if g.coaching_needed]

    def gate_summary(self, gates: List[NodeGate]) -> Dict[str, float]:
        """Get gate state distribution."""
        total = len(gates)
        if total == 0:
            return {"total": 0, "GREEN": 0, "YELLOW": 0, "RED": 0, "ready_pct": 0.0}
        green = sum(1 for g in gates if g.state == GateState.GREEN)
        return {
            "total": total,
            "GREEN": green,
            "YELLOW": sum(1 for g in gates if g.state == GateState.YELLOW),
            "RED": sum(1 for g in gates if g.state == GateState.RED),
            "ready_pct": (green / total * 100),
        }


class PTSDTracker:
    """Track PTSD (failed paths) and PSD (successful paths) per node.

    PTSD Arrays: Failed path memory
      - Increments when node leads to bad outcome
      - Decays slowly over time
      - ptsd_weight >= 0.50 → RED gate (blocks node)

    PSD Arrays: Positive signal history
      - Increments when node leads to good outcome
      - Rewards successful patterns
      - Reduces PTSD slightly on success
    """

    def __init__(self):
        self.ptsd_weights: Dict[str, float] = {}
        self.psd_weights: Dict[str, float] = {}
        self.failure_counts: Dict[str, int] = {}
        self.success_counts: Dict[str, int] = {}

        # Learning rates
        self.PTSD_INCREMENT = 0.15
        self.PTSD_DECAY = 0.02
        self.PSD_INCREMENT = 0.10
        self.PSD_DECAY = 0.01

    def record_failure(self, node_id: str, severity: float = 1.0) -> float:
        """Record failed path through this node.

        Args:
            node_id: Node that led to failure.
            severity: Failure severity (0-1, scales increment).

        Returns:
            New PTSD weight.
        """
        current = self.ptsd_weights.get(node_id, 0.0)
        increment = self.PTSD_INCREMENT * severity
        new_weight = min(1.0, current + increment)

        self.ptsd_weights[node_id] = new_weight
        self.failure_counts[node_id] = (
            self.failure_counts.get(node_id, 0) + 1
        )
        return new_weight

    def record_success(self, node_id: str, reward: float = 1.0) -> float:
        """Record successful path through this node.

        Args:
            node_id: Node that led to success.
            reward: Reward magnitude (0-1, scales increment).

        Returns:
            New PSD weight.
        """
        current = self.psd_weights.get(node_id, 0.0)
        increment = self.PSD_INCREMENT * reward
        new_weight = min(1.0, current + increment)

        self.psd_weights[node_id] = new_weight
        self.success_counts[node_id] = (
            self.success_counts.get(node_id, 0) + 1
        )

        # Reduce PTSD slightly on success
        if node_id in self.ptsd_weights:
            self.ptsd_weights[node_id] = max(
                0.0, self.ptsd_weights[node_id] - 0.05
            )

        return new_weight

    def decay_all(self) -> None:
        """Apply time-based decay to all weights."""
        for node_id in list(self.ptsd_weights.keys()):
            self.ptsd_weights[node_id] = max(
                0.0, self.ptsd_weights[node_id] - self.PTSD_DECAY
            )
        for node_id in list(self.psd_weights.keys()):
            self.psd_weights[node_id] = max(
                0.0, self.psd_weights[node_id] - self.PSD_DECAY
            )

    def get_ptsd_weight(self, node_id: str) -> float:
        return self.ptsd_weights.get(node_id, 0.0)

    def get_psd_weight(self, node_id: str) -> float:
        return self.psd_weights.get(node_id, 0.0)

    def get_blocked_nodes(self, threshold: float = 0.50) -> List[str]:
        """Get nodes blocked by PTSD (weight >= threshold)."""
        return [
            nid
            for nid, weight in self.ptsd_weights.items()
            if weight >= threshold
        ]

    def save_state(self, filepath: str) -> None:
        """Save PTSD/PSD state to JSON."""
        state = {
            "ptsd_weights": self.ptsd_weights,
            "psd_weights": self.psd_weights,
            "failure_counts": self.failure_counts,
            "success_counts": self.success_counts,
        }
        with open(filepath, "w") as f:
            json.dump(state, f, indent=2)

    def load_state(self, filepath: str) -> None:
        """Load PTSD/PSD state from JSON."""
        with open(filepath, "r") as f:
            state = json.load(f)
        self.ptsd_weights = state.get("ptsd_weights", {})
        self.psd_weights = state.get("psd_weights", {})
        self.failure_counts = state.get("failure_counts", {})
        self.success_counts = state.get("success_counts", {})
