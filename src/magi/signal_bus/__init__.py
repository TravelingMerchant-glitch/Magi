"""
Signal Bus — 40 Hz cognitive signal bus, coaching, journaling, session promotion.

Adapted from experiments/v003 (2025-05).
"""

from magi.signal_bus.cycle_state import InferenceCycleState
from magi.signal_bus.cognitive_signal_bus import CognitiveSignalBus, BusSignal, BusEvent
from magi.signal_bus.coaching import CoachInjector
from magi.signal_bus.journal_capture import JournalCapture
from magi.signal_bus.session_promoter import SessionPromoter

__all__ = [
    "InferenceCycleState",
    "CognitiveSignalBus",
    "BusSignal",
    "BusEvent",
    "CoachInjector",
    "JournalCapture",
    "SessionPromoter",
]
