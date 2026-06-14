"""
SessionPromoter — promotes G-gated session knowledge to main-line alias_map.

Adapted from experiments/v003/src/utils/train/session_promoter.py (2025-05).

Flow:
  promote_session(session_id) →
    1. Get all journal entries for session_id where gate=G
    2. Extract new word→node_id pairs from think_traces
    3. Append to alias_map.json tagged with _session:<uuid>
    4. Transition journal entries: staged → promoted
    5. Emit session_promote event

Later training (backprop_uuid):
  1. Get promoted entries for session_id
  2. Generate training pairs: {input_ids, labels, node_id, axis}
  3. After G-routing-check pass: remove _session tag → permanent alias

Integration: magi.signal_bus.session_promoter
Used by: CurriculumTrainer (Phase 5), REPL (Phase U)
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from magi.config import BUILD_DIR as _DEFAULT_BUILD_DIR

_GATE_G_PAT = re.compile(r'gate[=:"]+G')
_NODE_ID_PAT = re.compile(r'node[_"]id[=:"]+([A-Za-z0-9_.]+)')
_AXIS_PAT = re.compile(r'axis[=:"]+([A-Z]+)')
_WORD_PAT = re.compile(r"\b([a-zA-Z]{4,})\b")


class SessionPromoter:
    """Promotes G-gated session knowledge to main-line alias_map.

    Args:
        journal: live JournalCapture instance.
        build_dir: path to build/ (alias_map.json location).
    """

    def __init__(self, journal: Any, build_dir: str | Path = _DEFAULT_BUILD_DIR):
        self._journal = journal
        self._build_dir = Path(build_dir)
        self._alias_path = self._build_dir / "alias_map.json"

    def promote_session(self, session_id: str) -> dict:
        """Promote G-gated entries from session_id to main-line.

        Returns summary: {promoted_count, new_aliases, session_id, ts}.
        """
        entries = self._journal.get_session_entries(session_id)
        g_entries = [e for e in entries if self._is_g_gated(e)]

        new_pairs: dict[str, str] = {}
        for e in g_entries:
            content = e.get("content", "")
            if isinstance(content, list):
                content = " ".join(content)
            node_id = self._extract(content, _NODE_ID_PAT)
            if not node_id:
                continue
            words = [
                w.lower() for w in _WORD_PAT.findall(content) if len(w) > 3
            ]
            for w in words:
                if w not in new_pairs:
                    new_pairs[w] = node_id

        n_written = self._write_alias_pairs(session_id, new_pairs)

        for e in g_entries:
            try:
                self._journal.transition(e["entry_id"], "promoted")
            except Exception:
                pass

        ts = datetime.now().isoformat(timespec="seconds")
        self._journal.capture(
            "session_promote",
            f"session={session_id} promoted={n_written} ts={ts}",
            tags=["promotion", f"session:{session_id[:8]}"],
            metadata={
                "session_id": session_id,
                "promoted_count": len(g_entries),
                "new_aliases": n_written,
                "ts": ts,
            },
        )

        return {
            "session_id": session_id,
            "promoted_count": len(g_entries),
            "new_aliases": n_written,
            "pairs_sample": dict(list(new_pairs.items())[:5]),
            "ts": ts,
        }

    def backprop_uuid(self, session_id: str) -> list[dict]:
        """Generate training pairs from promoted session entries."""
        entries = self._journal.get_session_entries(session_id)
        promoted = [e for e in entries if e.get("state") == "promoted"]

        pairs = []
        for e in promoted:
            content = e.get("content", "")
            if isinstance(content, list):
                content = " ".join(content)
            node_id = self._extract(content, _NODE_ID_PAT)
            axis = self._extract(content, _AXIS_PAT) or "WHAT"
            if not node_id:
                continue
            pairs.append(
                {
                    "text": content[:512],
                    "node_id": node_id,
                    "axis": axis,
                    "session": session_id,
                    "entry_id": e.get("entry_id", ""),
                }
            )
        return pairs

    def permanent_promote(self, session_id: str) -> int:
        """Remove _session tag — makes aliases permanent. Returns count."""
        alias = self._load_alias()
        count = 0
        session_tag = f"_session:{session_id}"
        for word, value in alias.items():
            if isinstance(value, dict) and value.get("_session") == session_id:
                alias[word] = value["node_id"]
                count += 1
        self._save_alias(alias)
        return count

    def _load_alias(self) -> dict:
        if self._alias_path.exists():
            with open(self._alias_path) as f:
                return json.load(f)
        return {}

    def _save_alias(self, alias: dict) -> None:
        self._build_dir.mkdir(parents=True, exist_ok=True)
        with open(self._alias_path, "w") as f:
            json.dump(alias, f, indent=2)

    def _write_alias_pairs(self, session_id: str, pairs: dict[str, str]) -> int:
        alias = self._load_alias()
        count = 0
        for word, node_id in pairs.items():
            if word not in alias:
                alias[word] = {"node_id": node_id, "_session": session_id}
                count += 1
        self._save_alias(alias)
        return count

    @staticmethod
    def _is_g_gated(entry: dict) -> bool:
        content = entry.get("content", "")
        if isinstance(content, list):
            content = " ".join(content)
        tags = entry.get("tags", [])
        return "gate:G" in tags or bool(_GATE_G_PAT.search(content))

    @staticmethod
    def _extract(text: str, pat: re.Pattern) -> str:
        m = pat.search(text)
        return m.group(1) if m else ""
