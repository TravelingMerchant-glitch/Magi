#!/usr/bin/env python3
"""
Trust assertion datatypes.

AssertionResult: Outcome of 3-axis check (Deterministic, Probabilistic, Morphological).
TrustSignature: Accumulated trust weight with G/Y/R status and proof.
"""
from typing import NamedTuple


class AssertionResult(NamedTuple):
    """Result of dual-pass 3-axis assertion check on a single input."""

    deterministic: int  # 0 or 1 — conformance to domain axioms
    probabilistic: int  # 0 or 1 — confidence interval threshold check
    morphological: int  # 0 or 1 — tensor shape/dimensionality/type check

    def calculate_score(self) -> int:
        """Binary AND across all three axes. All must pass for score=1."""
        return self.deterministic * self.probabilistic * self.morphological


class TrustSignature(NamedTuple):
    """Output of trust accumulation for a single axis (X, Y, Z, or i)."""

    level: str  # "X", "Y", "Z", or "i"
    weight: float  # accumulated trust weight [0.0, 1.0]
    trust_status: str  # "GREEN", "YELLOW", or "RED"
    proof: str  # human-readable explanation of the status
