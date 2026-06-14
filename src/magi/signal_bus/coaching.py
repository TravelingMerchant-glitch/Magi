"""
CoachInjector — generates <coach> blocks from taxonomy oral_verb_map.

Adapted from experiments/v003/src/utils/journal/coach_injector.py (2025-05).

oral_verb_map is defined on every taxonomy node:
  {
    "PRIMITIVE": {"gap": "...", "unknown": "...", "full": "..."},
    "INFERRED":  {"gap": "...", "unknown": "...", "full": "..."},
    "OBSERVED":  {"gap": "...", "unknown": "...", "full": "..."}
  }

The 9-state matrix (3 inference levels × 3 gap states):
  PRIMITIVE — L1 axis (WHAT/WHERE/WHEN), any confidence
  INFERRED  — L2 axis (WHY/WHO/HOW/WHICH), or L1 with low confidence
  OBSERVED  — gate=G (confidence >= gap_threshold)

  unknown — confidence == 0.0, no signal at all
  gap     — 0 < confidence < 0.5, partial match
  full    — confidence >= 0.5, pattern attributed

<coach> block format:
  <coach node="01.00.11" axis="HOW" gate="Y" level="INFERRED" state="gap">
    partial match — need more data
  </coach>

Integration: magi.signal_bus.coaching
Used by: magi.model.modeling_hum_gpt (coaching signal injection)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

_L1_AXES = {"WHAT", "WHERE", "WHEN"}
_L2_AXES = {"WHY", "WHO", "HOW", "WHICH"}


class CoachInjector:
    """Generates <coach> blocks from taxonomy oral_verb_map.

    Args:
        node_table: dict {node_id: node_record} from node_table.json.
        emit_coach: callable emitter for coach_block token_type.
    """

    def __init__(self, node_table: dict, emit_coach: Optional[Callable] = None):
        self._nodes = node_table
        self._emit_coach = emit_coach or (lambda *a, **kw: None)

    @classmethod
    def from_build(
        cls,
        build_dir: str,
        emit_coach: Optional[Callable] = None,
    ) -> "CoachInjector":
        """Load node_table.json from build artifacts."""
        path = Path(build_dir) / "node_table.json"
        if path.exists():
            with open(path) as f:
                raw = json.load(f)
            if isinstance(raw, list):
                table = {n["node_id"]: n for n in raw if "node_id" in n}
            else:
                table = raw
        else:
            table = {}
        return cls(table, emit_coach)

    def inject(
        self,
        node_id: str,
        axis: str,
        gate: str,  # "G" | "Y" | "R"
        confidence: float,
    ) -> str:
        """Build and emit a <coach> block for a taxonomy node.

        Returns the <coach> block string.
        """
        node = self._nodes.get(node_id, {})
        verb_map = node.get("oral_verb_map", {})
        level = self._inference_level(axis, confidence)
        state = self._gap_state(confidence)
        text = (verb_map.get(level) or {}).get(state, "")

        if not text:
            text = self._fallback_text(level, state, axis)

        block = (
            f'<coach node="{node_id}" axis="{axis}" '
            f'gate="{gate}" level="{level}" state="{state}">\n'
            f"  {text}\n"
            f"</coach>"
        )

        if self._emit_coach:
            self._emit_coach(
                block,
                tags=[f"gate:{gate}", f"axis:{axis}", f"level:{level}", f"state:{state}"],
                node_id=node_id,
                axis=axis,
                gate=gate,
                confidence=round(confidence, 4),
            )

        return block

    def inject_batch(self, activations: list[dict]) -> list[str]:
        """Inject coach blocks for a list of activated nodes.

        Each activation dict: {node_id, axis, gate, confidence}.
        Returns list of <coach> block strings.
        """
        return [self.inject(**a) for a in activations]

    @staticmethod
    def _inference_level(axis: str, confidence: float) -> str:
        if confidence >= 0.70:
            return "OBSERVED"
        if axis in _L2_AXES:
            return "INFERRED"
        return "PRIMITIVE"

    @staticmethod
    def _gap_state(confidence: float) -> str:
        if confidence == 0.0:
            return "unknown"
        if confidence < 0.50:
            return "gap"
        return "full"

    @staticmethod
    def _fallback_text(level: str, state: str, axis: str) -> str:
        """Default coach text when oral_verb_map is absent or empty."""
        _fallbacks = {
            ("PRIMITIVE", "unknown"): f"no signal detected for {axis}",
            ("PRIMITIVE", "gap"): f"{axis} signal partial — entity not fully anchored",
            ("PRIMITIVE", "full"): f"{axis} grounded — entity confirmed",
            ("INFERRED", "unknown"): f"{axis} inference blocked — L1 not established",
            ("INFERRED", "gap"): f"{axis} partial attribution — need more L1 context",
            ("INFERRED", "full"): f"{axis} attributed with confidence",
            ("OBSERVED", "unknown"): "observation pending confirmation",
            ("OBSERVED", "gap"): "observation partial — route check required",
            ("OBSERVED", "full"): "observation confirmed — G-gate achieved",
        }
        return _fallbacks.get((level, state), f"{level}/{state} — {axis}")
