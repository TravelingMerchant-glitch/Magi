"""
L1→L2 Hierarchical Gating — structural dependency enforcement.

Adapted from experiments/v003/src/core/l1_l2_gating.py (2025-05).

Implements the dependency structure where L2 axes (WHY, WHO, HOW, WHICH)
require L1 grounding (WHAT, WHERE, WHEN) before they can activate.

Formula: l2_score *= sigmoid(steepness * (l1_product - threshold))

If L1 is weak (product < threshold), L2 is forced to ~0, structurally
preventing hallucinated causal/procedural reasoning without entity grounding.

Also provides AttributeGrounding: validates query attributes against
node attribute_potentials with physics-bounded range checks.

Integration: magi.gating.l1_l2_gating
Used by: magi.gating.sixw1h_router (L1/L2 dependency checks),
         magi.model.modeling_hum_gpt (attribute-gated candidate filtering)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class W6H1Activation:
    """6W1H axis activations for a single token or node.

    L1 (unconditional): WHAT, WHERE, WHEN
    L2 (gated by L1):   WHY, WHO, HOW, WHICH
    """

    WHAT: float = 0.0
    WHERE: float = 0.0
    WHEN: float = 0.0
    WHY: float = 0.0
    WHO: float = 0.0
    HOW: float = 0.0
    WHICH: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {
            "WHAT": self.WHAT,
            "WHERE": self.WHERE,
            "WHEN": self.WHEN,
            "WHY": self.WHY,
            "WHO": self.WHO,
            "HOW": self.HOW,
            "WHICH": self.WHICH,
        }

    def l1_axes(self) -> Dict[str, float]:
        return {"WHAT": self.WHAT, "WHERE": self.WHERE, "WHEN": self.WHEN}

    def l2_axes(self) -> Dict[str, float]:
        return {
            "WHY": self.WHY,
            "WHO": self.WHO,
            "HOW": self.HOW,
            "WHICH": self.WHICH,
        }


class L1L2Gating:
    """Implements hierarchical dependency gating.

    Formula: l2_score *= sigmoid(steepness * (l1_product - threshold))

    If L1 weak → L2 forced to ~0 (prevents hallucination structurally).
    """

    def __init__(
        self,
        l1_threshold: float = 0.6,
        sigmoid_steepness: float = 10.0,
    ):
        self.l1_threshold = l1_threshold
        self.sigmoid_steepness = sigmoid_steepness

        # Dependency matrix: which L1 axes each L2 axis depends on
        self.dependencies: Dict[str, List[str]] = {
            "WHY": ["WHAT", "WHERE"],
            "WHO": ["WHERE"],
            "HOW": ["WHAT", "WHEN"],
            "WHICH": ["WHAT", "WHERE"],
        }

    def apply_gating(
        self,
        activations: W6H1Activation,
        debug: bool = False,
    ) -> W6H1Activation:
        """Apply L1→L2 gating to activations.

        Args:
            activations: Initial 6W1H activations.
            debug: Print debug info.

        Returns:
            Gated activations (L2 scores modified by gate factor).
        """
        gated = W6H1Activation(**activations.to_dict())

        if debug:
            print(f"\nL1→L2 Gating (threshold={self.l1_threshold}):")

        for l2_axis, l1_deps in self.dependencies.items():
            l1_scores = [getattr(activations, axis) for axis in l1_deps]
            l1_product = np.prod(l1_scores)

            # Sigmoid gate: l1_product < threshold → gate closes
            gate_factor = self._sigmoid(l1_product - self.l1_threshold)

            original_score = getattr(activations, l2_axis)
            gated_score = original_score * gate_factor
            setattr(gated, l2_axis, gated_score)

            if debug:
                print(
                    f"  {l2_axis}: {original_score:.3f} → {gated_score:.3f} "
                    f"(L1_prod={l1_product:.3f}, gate={gate_factor:.3f})"
                )

        return gated

    def check_violation(self, activations: W6H1Activation) -> List[str]:
        """Check if any L2 axis is active without sufficient L1 grounding.

        Returns:
            List of violation descriptions (empty = all valid).
        """
        violations = []

        for l2_axis, l1_deps in self.dependencies.items():
            l2_score = getattr(activations, l2_axis)
            if l2_score < 0.1:  # Not active
                continue

            l1_scores = [getattr(activations, axis) for axis in l1_deps]
            l1_product = np.prod(l1_scores)

            if l1_product < self.l1_threshold:
                violations.append(
                    f"{l2_axis}={l2_score:.2f} but {l1_deps} "
                    f"product={l1_product:.2f} < {self.l1_threshold}"
                )

        return violations

    def _sigmoid(self, x: float) -> float:
        """Sigmoid activation with configurable steepness."""
        return 1.0 / (1.0 + np.exp(-self.sigmoid_steepness * x))


class AttributeGrounding:
    """Checks if query attributes match node attribute potentials.

    If attributes don't converge → RED gate (can't violate physics).
    Recursion bottoms out at real units (hertz, decibels, meters, joules).
    """

    def __init__(self, taxonomy_nodes: Dict[str, Dict]):
        self.nodes = taxonomy_nodes

    def check_grounding(
        self,
        node_id: str,
        query_attributes: Dict[str, float],
        tolerance: float = 0.2,
    ) -> Tuple[bool, float, List[str]]:
        """Check if query attributes ground in node's attribute potentials.

        Args:
            node_id: Node to check.
            query_attributes: {attr_name: value} from query.
            tolerance: Allowed deviation from attribute potential.

        Returns:
            (grounded: bool, match_score: float, mismatches: List[str])
        """
        node_data = self.nodes.get(node_id, {})
        node_attrs = (
            node_data.get("taxonomy", {})
            .get("attribute_potentials", {})
        )

        if not node_attrs:
            return True, 1.0, []

        matches = []
        mismatches = []

        for attr_name, query_value in query_attributes.items():
            if attr_name not in node_attrs:
                continue

            potential = node_attrs[attr_name]

            if isinstance(potential, dict):
                attr_range = potential.get("range", [0.0, 1.0])
                attr_base = potential.get("base", 0.5)

                in_range = attr_range[0] <= query_value <= attr_range[1]
                deviation = abs(query_value - attr_base)

                if in_range and deviation <= tolerance:
                    matches.append(attr_name)
                else:
                    mismatches.append(
                        f"{attr_name}: query={query_value:.2f} "
                        f"vs base={attr_base:.2f}±{tolerance} "
                        f"range=[{attr_range[0]:.2f}, {attr_range[1]:.2f}]"
                    )

        total_checked = len(matches) + len(mismatches)
        match_score = (
            len(matches) / total_checked if total_checked > 0 else 1.0
        )

        # Grounded if >80% of checked attributes match
        grounded = match_score >= 0.8

        return grounded, match_score, mismatches
