"""
R/Y/G Gate — confidence-based routing state for taxonomy nodes.

Adapted from experiments/v003/src/core/ryg_gate.py (2025-05).

Each node starts at its gate_default from the taxonomy (G / Y / R).
  G (Green)  — confidence >= threshold; node is ready to attend
  Y (Yellow) — confidence is building; L1 established, L2 opening
  R (Red)    — blocked; node or axis not ready

Gate transitions:
  R → Y: L1 prerequisite axes confirmed
  Y → G: confidence score crosses node's gap_threshold
  G → Y: doubt_coefficient spike (uncertainty injection)
  Any → R: explicit block or ptsd_weight spike

Integration: magi.gating.ryg_gate
Used by: magi.model.modeling_hum_gpt (taxonomy cross-attention gating)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List


class GateColor(Enum):
    GREEN = "G"
    YELLOW = "Y"
    RED = "R"


@dataclass
class NodeGateState:
    """Per-node R/Y/G state."""

    node_id: str
    color: GateColor
    confidence: float = 0.0
    gap_threshold: float = 0.5
    ptsd_weight: float = 0.0  # avoidance/failure history signal
    brain_compartment: str = ""
    lock: bool = False  # G-lock propagates to contributes_to targets


@dataclass
class GateState:
    """Manages R/Y/G state for all nodes in a session."""

    nodes: Dict[str, NodeGateState] = field(default_factory=dict)

    def load_gate_index(self, gate_index: dict) -> None:
        """Initialize node states from a gate_index dict (from taxonomy build)."""
        for node_id, info in gate_index.items():
            default_color = GateColor(info.get("gate_default", "Y"))
            self.nodes[node_id] = NodeGateState(
                node_id=node_id,
                color=default_color,
                gap_threshold=float(info.get("gap_threshold", 0.5)),
                brain_compartment=info.get("brain_compartment", ""),
            )

    def gate(self, node_id: str) -> GateColor:
        """Get current gate color for a node."""
        n = self.nodes.get(node_id)
        return n.color if n else GateColor.YELLOW

    def is_open(self, node_id: str) -> bool:
        """Is the node open for attention? (GREEN or YELLOW)."""
        return self.gate(node_id) in (GateColor.GREEN, GateColor.YELLOW)

    def update_confidence(self, node_id: str, confidence: float) -> GateColor:
        """Update confidence and recompute gate color.

        Formula: effective = confidence * (1.0 - ptsd_weight)
        GREEN:  effective >= gap_threshold AND not explicitly RED
        YELLOW: effective >= gap_threshold * 0.5 AND not explicitly RED
        RED:    effective < gap_threshold * 0.5 (or G→Y on doubt spike)
        """
        n = self.nodes.get(node_id)
        if n is None:
            return GateColor.YELLOW
        n.confidence = confidence
        effective = confidence * (1.0 - n.ptsd_weight)
        if effective >= n.gap_threshold:
            if n.color == GateColor.RED:
                pass  # explicit block — do not auto-open
            else:
                n.color = GateColor.GREEN
                n.lock = True
        elif effective >= n.gap_threshold * 0.5:
            if n.color != GateColor.RED:
                n.color = GateColor.YELLOW
                n.lock = False
        else:
            if n.color == GateColor.GREEN:
                n.color = GateColor.YELLOW  # doubt spike can drop G → Y
                n.lock = False
        return n.color

    def block(self, node_id: str) -> None:
        """Explicitly block a node (set RED)."""
        n = self.nodes.get(node_id)
        if n:
            n.color = GateColor.RED
            n.lock = False

    def unblock(self, node_id: str) -> None:
        """Remove explicit block (set YELLOW)."""
        n = self.nodes.get(node_id)
        if n:
            n.color = GateColor.YELLOW

    def update_ptsd(self, node_id: str, ptsd_weight: float) -> None:
        """Update PTSD weight for a node (clamped [0, 1])."""
        n = self.nodes.get(node_id)
        if n:
            n.ptsd_weight = max(0.0, min(1.0, ptsd_weight))

    def propagate_g_lock(
        self, node_id: str, relation_graph: dict
    ) -> List[str]:
        """G-lock on node_id reduces uncertainty on contributes_to targets.

        A GREEN-locked node propagates confidence to its contributes_to children,
        helping them open faster. Does NOT override explicit RED blocks.
        """
        n = self.nodes.get(node_id)
        if not n or not n.lock:
            return []
        propagated = []
        for target_id in relation_graph.get(node_id, {}).get(
            "contributes_to", []
        ):
            t = self.nodes.get(target_id)
            if t and t.color == GateColor.RED:
                pass  # respect explicit blocks
            elif t and t.color == GateColor.YELLOW:
                t.confidence = max(t.confidence, n.confidence * 0.6)
                propagated.append(target_id)
        return propagated

    def gate_mask(self, node_ids: List[str]) -> List[bool]:
        """Return a boolean mask: True = node is open (G or Y)."""
        return [self.is_open(nid) for nid in node_ids]

    def snapshot(self) -> dict:
        """Return a dict of non-default gate states (for journaling)."""
        return {
            nid: {
                "color": n.color.value,
                "confidence": n.confidence,
                "lock": n.lock,
            }
            for nid, n in self.nodes.items()
            if n.color != GateColor.YELLOW  # only non-default states
        }


@dataclass
class RYGGate:
    """Session-level R/Y/G gate controller. Wraps GateState.

    Usage:
        gate = RYGGate.from_gate_index(gate_index_dict)
        gate.process_hop("node_42", confidence=0.85, relation_graph=graph)
        open_nodes = gate.open_mask(all_node_ids)
    """

    state: GateState = field(default_factory=GateState)

    @classmethod
    def from_gate_index(cls, gate_index: dict) -> "RYGGate":
        """Create a RYGGate initialized from a gate_index dict."""
        gate = cls()
        gate.state.load_gate_index(gate_index)
        return gate

    def process_hop(
        self,
        node_id: str,
        confidence: float,
        ptsd_weight: float = 0.0,
        relation_graph: dict | None = None,
    ) -> GateColor:
        """Process one inference hop: update PTSD + confidence, propagate G-locks."""
        self.state.update_ptsd(node_id, ptsd_weight)
        color = self.state.update_confidence(node_id, confidence)
        if color == GateColor.GREEN and relation_graph:
            self.state.propagate_g_lock(node_id, relation_graph)
        return color

    def open_mask(self, node_ids: List[str]) -> List[bool]:
        """Boolean mask: True for each node that is open (G or Y)."""
        return self.state.gate_mask(node_ids)
