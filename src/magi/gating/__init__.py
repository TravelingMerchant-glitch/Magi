"""
Gating infrastructure — R/Y/G trust gating, 6W1H routing, L1/L2 dependency enforcement.

Adapted from experiments/v003/src/core/ (2025-05).
"""

from magi.gating.ryg_gate import RYGGate, GateColor, GateState, NodeGateState
from magi.gating.sixw1h_router import SixW1HRouter, AXIS_TO_IDX, IDX_TO_AXIS
from magi.gating.l1_l2_gating import L1L2Gating, AttributeGrounding, W6H1Activation
from magi.gating.gate_logic import GateLogic, PTSDTracker, NodeGate

__all__ = [
    "RYGGate",
    "GateColor",
    "GateState",
    "NodeGateState",
    "SixW1HRouter",
    "AXIS_TO_IDX",
    "IDX_TO_AXIS",
    "L1L2Gating",
    "AttributeGrounding",
    "W6H1Activation",
    "GateLogic",
    "PTSDTracker",
    "NodeGate",
]
