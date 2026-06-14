"""
Cognitive Signal Bus — 40 Hz inter-compartment signal routing.

Adapted from experiments/v003/src/core/omega_signal_bus.py (2025-05).

Implements the omega_signal_bus spec:
  - 10 signal types on a 40 Hz clock
  - EMA tracking for: doubt_coefficient, salience_gate, conflict_flag, attribution_tag
  - Ring-buffer event log (256 capacity)
  - 8 inference-cycle states

Integration: magi.signal_bus.cognitive_signal_bus
Used by: magi.model.modeling_hum_gpt (forward pass signal tracking)
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from magi.signal_bus.cycle_state import InferenceCycleState


class BusSignal(Enum):
    """Ten signal types carried on the cognitive signal bus."""

    DOUBT_COEFFICIENT = "doubt_coefficient"  # omega_0 → salience_network
    SALIENCE_GATE = "salience_gate"  # salience_network → all
    CONFLICT_FLAG = "conflict_flag"  # omega_3 → salience_network
    ATTRIBUTION_TAG = "attribution_tag"  # cross-domain convergence event
    CANDIDATE_SIGNAL = "candidate_signal"  # alpha_inf → alpha_1
    FEEDBACK_SIGNAL = "feedback_signal"  # alpha_0 → alpha_1 (residual)
    PATTERN_SIGNAL = "pattern_signal"  # omega_2 → alpha_inf (KV cache)
    PIXEL_VECTOR = "pixel_vector"  # vision input (stub)
    PHONEME_VECTOR = "phoneme_vector"  # audio input (stub)
    MOTOR_COMMAND = "motor_command"  # motor_output (stub)


@dataclass
class BusEvent:
    """A single event on the signal bus."""

    signal: BusSignal
    value: Any
    node_id: Optional[str] = None
    compartment: Optional[str] = None
    timestamp: float = field(default_factory=time.monotonic)
    cycle_state: InferenceCycleState = InferenceCycleState.IDLE
    meta: dict = field(default_factory=dict)


class CognitiveSignalBus:
    """Inter-compartment signal bus implementing the omega_signal_bus spec.

    Key signals tracked via EMA:
      doubt_coefficient  — uncertainty (omega_0 / PAG)
      salience_gate      — attention gating (salience_network / ACC)
      conflict_flag      — competing domain signals (omega_3 / amygdala)
      attribution_tag    — cross-domain convergence detection

    The bus runs at a nominal 40 Hz clock but is driven by forward pass calls,
    not a real-time timer.
    """

    EMA_ALPHA = 0.15  # smoothing factor for all EMA signals
    RING_SIZE = 256  # ring buffer capacity

    def __init__(self):
        self._doubt = 0.5  # start with moderate uncertainty
        self._salience = 0.5
        self._conflict = 0.0
        self._log: deque[BusEvent] = deque(maxlen=self.RING_SIZE)
        self._attribution_events: list[dict] = []
        self._cycle_state = InferenceCycleState.IDLE
        self._tick = 0

    # ── EMA update ────────────────────────────────────────────────────────

    def _ema(self, current: float, new_value: float) -> float:
        return (1 - self.EMA_ALPHA) * current + self.EMA_ALPHA * new_value

    # ── Signal emission ───────────────────────────────────────────────────

    def emit(
        self,
        signal: BusSignal,
        value: Any,
        node_id: Optional[str] = None,
        compartment: Optional[str] = None,
        meta: Optional[dict] = None,
    ) -> BusEvent:
        """Emit a signal onto the bus. Updates EMA-tracked scalars automatically."""
        event = BusEvent(
            signal=signal,
            value=value,
            node_id=node_id,
            compartment=compartment,
            cycle_state=self._cycle_state,
            meta=meta or {},
        )
        self._log.append(event)
        self._tick += 1

        if signal == BusSignal.DOUBT_COEFFICIENT and isinstance(value, (int, float)):
            self._doubt = self._ema(self._doubt, float(value))
        elif signal == BusSignal.SALIENCE_GATE and isinstance(value, (int, float)):
            self._salience = self._ema(self._salience, float(value))
        elif signal == BusSignal.CONFLICT_FLAG and isinstance(value, (int, float)):
            self._conflict = self._ema(self._conflict, float(value))
        elif signal == BusSignal.ATTRIBUTION_TAG and isinstance(value, (list, tuple)):
            self._attribution_events.append(
                {
                    "nodes": list(value),
                    "tick": self._tick,
                    "node_id": node_id,
                    "meta": meta or {},
                }
            )

        return event

    # ── Convenience methods ───────────────────────────────────────────────

    def update_doubt(self, value: float, node_id: Optional[str] = None) -> float:
        self.emit(BusSignal.DOUBT_COEFFICIENT, value, node_id=node_id, compartment="omega_0")
        return self._doubt

    def update_salience(self, value: float, node_id: Optional[str] = None) -> float:
        self.emit(BusSignal.SALIENCE_GATE, value, node_id=node_id, compartment="salience_network")
        return self._salience

    def flag_conflict(self, value: float, node_id: Optional[str] = None) -> float:
        self.emit(BusSignal.CONFLICT_FLAG, value, node_id=node_id, compartment="omega_3")
        return self._conflict

    def tag_attribution(self, node_ids: list[str], meta: Optional[dict] = None) -> None:
        self.emit(BusSignal.ATTRIBUTION_TAG, node_ids, meta=meta)

    # ── Cycle state management ────────────────────────────────────────────

    def set_cycle_state(self, state: InferenceCycleState) -> None:
        self._cycle_state = state

    def advance_cycle(self) -> InferenceCycleState:
        self._cycle_state = self._cycle_state.next()
        return self._cycle_state

    # ── State reads ───────────────────────────────────────────────────────

    @property
    def doubt(self) -> float:
        return self._doubt

    @property
    def salience(self) -> float:
        return self._salience

    @property
    def conflict(self) -> float:
        return self._conflict

    @property
    def cycle_state(self) -> InferenceCycleState:
        return self._cycle_state

    @property
    def tick_count(self) -> int:
        return self._tick

    def recent_log(self, n: int = 20) -> list[BusEvent]:
        return list(self._log)[-n:]

    def recent_attributions(self, n: int = 10) -> list[dict]:
        return self._attribution_events[-n:]

    def snapshot(self) -> dict:
        return {
            "doubt": self._doubt,
            "salience": self._salience,
            "conflict": self._conflict,
            "tick": self._tick,
            "cycle_state": self._cycle_state.value,
            "log_size": len(self._log),
            "attributions": len(self._attribution_events),
        }

    def reset(self) -> None:
        self._doubt = 0.5
        self._salience = 0.5
        self._conflict = 0.0
        self._log.clear()
        self._attribution_events.clear()
        self._tick = 0
        self._cycle_state = InferenceCycleState.IDLE
