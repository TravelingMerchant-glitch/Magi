"""
ExpertRegistry — Curriculum-gated compartment activation.

Maps curriculum levels (L0-L5) to which compartments are active.
Handles progressive unlocking as the model develops through the
6W1H interrogative curriculum.

Integration: magi.model.moe.expert_registry
Used by: MoERouter (active_compartments filtering), CurriculumController (Phase 5)
"""

from __future__ import annotations

from typing import Dict, FrozenSet, List, Optional

from magi.types import CompartmentID, CurriculumLevel, CURRICULUM_COMPARTMENTS


class ExpertRegistry:
    """Maps curriculum levels to active brain compartments.

    Usage:
        registry = ExpertRegistry()
        active = registry.get_active(CurriculumLevel.L1_SPATIAL)
        # → {BRAINSTEM, OCCIPITAL, THALAMUS, PARIETAL}
    """

    def __init__(self):
        # Use the mapping defined in magi.types
        self._level_map: Dict[CurriculumLevel, FrozenSet[CompartmentID]] = (
            CURRICULUM_COMPARTMENTS
        )

    def get_active(
        self, level: CurriculumLevel
    ) -> FrozenSet[CompartmentID]:
        """Return the set of active compartments at a given curriculum level."""
        return self._level_map.get(level, frozenset())

    def get_active_list(
        self, level: CurriculumLevel
    ) -> List[CompartmentID]:
        """Return active compartments as an ordered list."""
        return sorted(
            self._level_map.get(level, frozenset()),
            key=lambda c: c.value,
        )

    def is_active(self, compartment: CompartmentID, level: CurriculumLevel) -> bool:
        """Check if a compartment is active at a given level."""
        return compartment in self._level_map.get(level, frozenset())

    def get_level_for_compartment(
        self, compartment: CompartmentID
    ) -> Optional[CurriculumLevel]:
        """Return the first curriculum level at which a compartment unlocks."""
        for level in CurriculumLevel:
            if compartment in self._level_map.get(level, frozenset()):
                return level
        return None

    @property
    def total_compartments(self) -> int:
        return len(CompartmentID)

    def summary(self) -> Dict[str, list]:
        """Return a human-readable summary of the curriculum."""
        return {
            level.name: [c.name for c in self.get_active_list(level)]
            for level in CurriculumLevel
        }
