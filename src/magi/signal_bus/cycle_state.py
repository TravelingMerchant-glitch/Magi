"""
Inference Cycle State — 8-state machine for the 40 Hz cognitive signal bus.

Adapted from experiments/v003/src/core/omega_signal_bus.py (2025-05).

The 8 states form the backbone of the MAGI inference cycle:
  IDLE → PERCEIVE → QUERY → CANDIDATE_GEN → GATE → SETTLE → EMIT → SELF_REFERENCE → IDLE

Each state gates which subsystems are active and what signals are tracked.
"""

from __future__ import annotations

from enum import Enum


class InferenceCycleState(Enum):
    """Eight states of the 40 Hz inference cycle."""

    IDLE = "state_0_idle"
    PERCEIVE = "state_1_perceive"
    QUERY = "state_2_query"
    CANDIDATE_GEN = "state_3_candidate_gen"
    GATE = "state_4_gate"
    SETTLE = "state_5_settle"
    EMIT = "state_6_emit"
    SELF_REFERENCE = "state_7_self_reference"

    def next(self) -> "InferenceCycleState":
        """Advance to the next state in the cycle."""
        states = list(InferenceCycleState)
        idx = states.index(self)
        return states[(idx + 1) % len(states)]

    @classmethod
    def default_sequence(cls) -> list["InferenceCycleState"]:
        """Return the standard 8-state sequence (IDLE wraps to IDLE)."""
        return list(cls)
