"""
JournalCapture — config-driven structured JSONL journaling.

Adapted from experiments/v003/src/utils/journal/setup_journal.py (2025-05).

Provides append-only event capture with:
  - Session isolation (UUID-based)
  - Staged → promoted transition
  - Tag-based lookup
  - N-gram extraction from config

Integration: magi.signal_bus.journal_capture
Used by: CognitiveSignalBus, CoachInjector, CurriculumTrainer
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


class JournalCapture:
    """Append-only structured JSONL journal with session isolation.

    Usage:
        journal = JournalCapture("path/to/journal", session_id="abc-123")
        journal.capture("query", "What is osmosis?", tags=["biology"])
        journal.capture("think_block", "Let me think...", tags=["L1"])
        entries = journal.get_session_entries("abc-123")
    """

    def __init__(
        self,
        root_dir: str = "journal",
        session_id: Optional[str] = None,
        mode: str = "session",  # "session" | "main"
    ):
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.session_id = session_id or str(uuid.uuid4())
        self._events_path = self.root / "events.jsonl"
        self._entries: List[Dict[str, Any]] = []

    @classmethod
    def from_config(
        cls,
        config_path: str,
        root_dir: str,
        session_id: Optional[str] = None,
        mode: str = "session",
    ) -> "JournalCapture":
        """Create JournalCapture from a JSON config file."""
        config = {}
        if Path(config_path).exists():
            with open(config_path) as f:
                config = json.load(f)
        return cls(
            root_dir=config.get("root_dir", root_dir),
            session_id=session_id,
            mode=mode,
        )

    def capture(
        self,
        token_type: str,
        content: Any,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> str:
        """Capture an event to the journal.

        Args:
            token_type: Event type (e.g. "query", "think_block", "coach_block").
            content: Event content (string or dict).
            tags: Optional tags for lookup.
            metadata: Optional metadata dict.
            **kwargs: Additional fields stored on the entry.

        Returns:
            entry_id of the captured event.
        """
        entry_id = str(uuid.uuid4())
        entry = {
            "entry_id": entry_id,
            "session_id": self.session_id if self.mode == "session" else "main",
            "token_type": token_type,
            "content": content,
            "tags": tags or [],
            "metadata": metadata or {},
            "state": "staged",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        entry.update(kwargs)

        # Append to JSONL
        with open(self._events_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

        self._entries.append(entry)
        return entry_id

    def get_session_entries(
        self,
        session_id: Optional[str] = None,
        token_type: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve entries filtered by session, type, and/or tags."""
        sid = session_id or self.session_id
        results = []
        for e in self._entries:
            if e.get("session_id") != sid:
                continue
            if token_type and e.get("token_type") != token_type:
                continue
            if tags and not any(t in e.get("tags", []) for t in tags):
                continue
            results.append(e)
        return results

    def transition(self, entry_id: str, new_state: str) -> bool:
        """Transition an entry's state (staged → promoted)."""
        for e in self._entries:
            if e.get("entry_id") == entry_id:
                e["state"] = new_state
                self.capture(
                    "state_transition",
                    f"{entry_id} → {new_state}",
                    tags=["transition", new_state],
                )
                return True
        return False

    def snapshot(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "mode": self.mode,
            "total_entries": len(self._entries),
            "events_path": str(self._events_path),
        }

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass
