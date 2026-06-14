"""
SleepScheduler — wake/sleep/compact cycle orchestration.

Manages the alternating phases of training:
  Wake: standard forward + backward training
  Sleep: replay consolidation (REM-like + NREM-like)
  Compact: live weight pruning

Spec: docs/curriculum.md (sleep phase scheduling)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class SleepConfig:
    """Configuration for sleep/wake cycle scheduling."""

    sleep_interval_steps: int = 1000
    sleep_duration_steps: int = 200
    rem_ratio: float = 0.3  # fraction of sleep devoted to REM
    nrem_ratio: float = 0.7  # fraction of sleep devoted to NREM
    min_level_for_sleep: int = 2  # curriculum level required for replay
    compaction_interval_steps: int = 500
    compaction_prune_ratio: float = 0.1


class SleepScheduler:
    """Orchestrates wake/sleep/compact cycles during training.

    Usage:
        scheduler = SleepScheduler(SleepConfig())
        for step in range(max_steps):
            loss = train_step(batch)  # wake
            if scheduler.should_sleep(step):
                scheduler.run_sleep(model, replay_buffer, duration=200)
            if scheduler.should_compact(step):
                compactor.compact(current_loss)
    """

    def __init__(self, config: SleepConfig):
        self.config = config
        self.current_phase = "wake"
        self.steps_in_phase = 0
        self.total_sleep_steps = 0
        self.total_compact_steps = 0
        self.current_level = 0

    def should_sleep(self, step: int) -> bool:
        """Check if we should enter a sleep phase."""
        return (
            step > 0
            and step % self.config.sleep_interval_steps == 0
            and self.current_level >= self.config.min_level_for_sleep
        )

    def should_compact(self, step: int) -> bool:
        """Check if we should run compaction."""
        return (
            step > 0
            and step % self.config.compaction_interval_steps == 0
        )

    def get_replay_type(self, step: int) -> str:
        """Determine REM vs NREM for this sleep step."""
        steps_in_sleep = step % self.config.sleep_duration_steps
        threshold = int(self.config.sleep_duration_steps * self.config.rem_ratio)
        return "REM_like" if steps_in_sleep < threshold else "NREM_like"

    def set_level(self, level: int) -> None:
        self.current_level = level

    def snapshot(self) -> dict:
        return {
            "phase": self.current_phase,
            "steps_in_phase": self.steps_in_phase,
            "total_sleep_steps": self.total_sleep_steps,
            "total_compact_steps": self.total_compact_steps,
            "current_level": self.current_level,
        }
