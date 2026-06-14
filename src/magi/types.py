"""
Shared enums, dataclasses, and type aliases for the Magi package.

These types are used across subpackages and provide the common vocabulary
for compartments, trust states, curriculum levels, and signal types.
"""

from __future__ import annotations

from enum import Enum, auto
from typing import NamedTuple


# ---------------------------------------------------------------------------
# Compartment Identity
# ---------------------------------------------------------------------------


class CompartmentID(Enum):
    """Eight anatomical brain compartments plus MotorBus output pathway.

    These identity values are used in the connectome routing matrix,
    curriculum level gating, and compartment registry.
    """

    BRAINSTEM = auto()       # Autonomic regulation, positional encoding, temperature
    OCCIPITAL = auto()       # Token embedding, WHAT/WHO → Q vectors
    THALAMUS = auto()        # Diencephalon relay, priority gating, homeostatic drives
    PARIETAL = auto()        # WHERE/WHICH → K vectors, spatial binding
    TEMPORAL = auto()        # WHEN → V vectors, episodic pattern store
    LIMBIC = auto()          # WHY → valence/arousal/urgency modulation
    FRONTAL = auto()         # HOW (plan) → connectome-gated attention, conflict resolution
    CEREBELLAR = auto()      # HOW (refine) → fast balance loop, smoothing
    MOTOR_BUS = auto()       # Final fusion and output preparation

    @classmethod
    def from_string(cls, label: str) -> CompartmentID:
        """Resolve a compartment from a string label (case-insensitive).

        Accepts both short names ("frontal") and composite names ("motor_bus").
        """
        mapping = {
            "brainstem": cls.BRAINSTEM,
            "occipital": cls.OCCIPITAL,
            "thalamus": cls.THALAMUS,
            "diencephalon": cls.THALAMUS,
            "parietal": cls.PARIETAL,
            "temporal": cls.TEMPORAL,
            "limbic": cls.LIMBIC,
            "frontal": cls.FRONTAL,
            "cerebellar": cls.CEREBELLAR,
            "motor": cls.MOTOR_BUS,
            "motor_bus": cls.MOTOR_BUS,
        }
        return mapping[label.lower().strip()]


# ---------------------------------------------------------------------------
# Trust / Gating
# ---------------------------------------------------------------------------


class GateColor(Enum):
    """G/Y/R trust gate status for taxonomy nodes and compartments."""

    GREEN = "GREEN"    # Confidence >= threshold_high AND ptsd < threshold_low
    YELLOW = "YELLOW"  # Intermediate — requires additional grounding
    RED = "RED"        # Confidence < threshold_low OR ptsd >= threshold_high — blocked


class TrustStatus(Enum):
    """Accumulated trust status for a 6W1H axis."""

    GREEN = "GREEN"
    YELLOW = "YELLOW"
    RED = "RED"


# ---------------------------------------------------------------------------
# 6W1H Axis Identity
# ---------------------------------------------------------------------------


class AxisID(Enum):
    """Seven interrogative axes in hierarchical L1/L2 dependency order."""

    WHAT = "WHAT"      # L1 — entity identity (Q anchor)
    WHERE = "WHERE"    # L1 — spatial location (K anchor)
    WHEN = "WHEN"      # L1 — temporal position (V anchor)
    WHY = "WHY"        # L2 — causal reason (gated by WHAT, WHERE)
    WHO = "WHO"        # L2 — agent identity (gated by WHERE)
    HOW = "HOW"        # L2 — procedural method (gated by WHAT, WHEN)
    WHICH = "WHICH"    # L2 — selection among alternatives (gated by WHAT, WHERE)


# L1 axes are unconditional. L2 axes require L1 grounding.
L1_AXES = frozenset({AxisID.WHAT, AxisID.WHERE, AxisID.WHEN})
L2_AXES = frozenset({AxisID.WHY, AxisID.WHO, AxisID.HOW, AxisID.WHICH})

# L2 dependency map: which L1 axes must be grounded for this L2 axis to activate
L2_DEPENDENCIES: dict[AxisID, frozenset[AxisID]] = {
    AxisID.WHY: frozenset({AxisID.WHAT, AxisID.WHERE}),
    AxisID.WHO: frozenset({AxisID.WHERE}),
    AxisID.HOW: frozenset({AxisID.WHAT, AxisID.WHEN}),
    AxisID.WHICH: frozenset({AxisID.WHAT, AxisID.WHERE}),
}


# ---------------------------------------------------------------------------
# Compartment-to-Axis Mapping
# ---------------------------------------------------------------------------

# Which 6W1H axis each compartment primarily serves
COMPARTMENT_PRIMARY_AXIS: dict[CompartmentID, AxisID] = {
    CompartmentID.BRAINSTEM: AxisID.WHAT,    # Autonomic baseline — identity anchor
    CompartmentID.OCCIPITAL: AxisID.WHAT,   # Token → entity perception
    CompartmentID.THALAMUS: AxisID.WHAT,    # Sensory relay gating
    CompartmentID.PARIETAL: AxisID.WHERE,   # Spatial binding
    CompartmentID.TEMPORAL: AxisID.WHEN,    # Episodic sequence
    CompartmentID.LIMBIC: AxisID.WHY,       # Motivational valence
    CompartmentID.FRONTAL: AxisID.HOW,      # Executive planning
    CompartmentID.CEREBELLAR: AxisID.HOW,   # Refinement
    CompartmentID.MOTOR_BUS: AxisID.HOW,    # Output execution
}


# ---------------------------------------------------------------------------
# Curriculum Level
# ---------------------------------------------------------------------------


class CurriculumLevel(Enum):
    """Developmental staging levels for progressive compartment unlocking."""

    L0_SENSORIMOTOR = 0   # WHAT only — Brainstem + Occipital + Thalamus
    L1_SPATIAL = 1         # + WHERE/WHICH — Parietal unlocks
    L2_EPISODIC = 2        # + WHEN — Temporal unlocks
    L3_CAUSAL = 3          # + WHY — Limbic unlocks
    L4_PROCEDURAL = 4      # + HOW — Frontal + Cerebellar unlock
    L5_SELF_MODELLING = 5  # Full connectivity — Motor bus active


# Which compartments are active at each curriculum level
CURRICULUM_COMPARTMENTS: dict[CurriculumLevel, frozenset[CompartmentID]] = {
    CurriculumLevel.L0_SENSORIMOTOR: frozenset({
        CompartmentID.BRAINSTEM, CompartmentID.OCCIPITAL, CompartmentID.THALAMUS,
    }),
    CurriculumLevel.L1_SPATIAL: frozenset({
        CompartmentID.BRAINSTEM, CompartmentID.OCCIPITAL, CompartmentID.THALAMUS,
        CompartmentID.PARIETAL,
    }),
    CurriculumLevel.L2_EPISODIC: frozenset({
        CompartmentID.BRAINSTEM, CompartmentID.OCCIPITAL, CompartmentID.THALAMUS,
        CompartmentID.PARIETAL, CompartmentID.TEMPORAL,
    }),
    CurriculumLevel.L3_CAUSAL: frozenset({
        CompartmentID.BRAINSTEM, CompartmentID.OCCIPITAL, CompartmentID.THALAMUS,
        CompartmentID.PARIETAL, CompartmentID.TEMPORAL, CompartmentID.LIMBIC,
    }),
    CurriculumLevel.L4_PROCEDURAL: frozenset({
        CompartmentID.BRAINSTEM, CompartmentID.OCCIPITAL, CompartmentID.THALAMUS,
        CompartmentID.PARIETAL, CompartmentID.TEMPORAL, CompartmentID.LIMBIC,
        CompartmentID.FRONTAL, CompartmentID.CEREBELLAR,
    }),
    CurriculumLevel.L5_SELF_MODELLING: frozenset({
        CompartmentID.BRAINSTEM, CompartmentID.OCCIPITAL, CompartmentID.THALAMUS,
        CompartmentID.PARIETAL, CompartmentID.TEMPORAL, CompartmentID.LIMBIC,
        CompartmentID.FRONTAL, CompartmentID.CEREBELLAR, CompartmentID.MOTOR_BUS,
    }),
}


# ---------------------------------------------------------------------------
# Signal Types
# ---------------------------------------------------------------------------


class SignalType(Enum):
    """Signal types carried on the cognitive signal bus."""

    DOUBT = auto()
    SALIENCE = auto()
    CONFLICT = auto()
    ATTRIBUTION = auto()
    COACHING = auto()
    GATE_CHANGE = auto()
    SURPRISE = auto()
    TRUST_UPDATE = auto()
    CURRICULUM_ADVANCE = auto()
    CONSOLIDATION_TRIGGER = auto()


# ---------------------------------------------------------------------------
# Inference Cycle States
# ---------------------------------------------------------------------------


class CycleState(Enum):
    """Eight states of the 40 Hz inference cycle."""

    IDLE = 0
    PERCEIVE = 1
    QUERY = 2
    CANDIDATE_GEN = 3
    GATE = 4
    SETTLE = 5
    EMIT = 6
    SELF_REFERENCE = 7


# ---------------------------------------------------------------------------
# Output Mode (DPM)
# ---------------------------------------------------------------------------


class DPMMode(Enum):
    """Deterministic / Probabilistic / Morphological output gating modes."""

    DETERMINISTIC = "D"   # Domain-axiom-constrained output
    PROBABILISTIC = "P"   # Confidence-interval-sampled output
    MORPHOLOGICAL = "M"   # Tensor-shape/type-verified output
