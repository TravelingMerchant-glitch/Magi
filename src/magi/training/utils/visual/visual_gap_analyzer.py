#!/usr/bin/env python3
"""
visual_gap_analyzer.py — Visual entity gap analysis pipeline for MILESTONE 2.

Mirrors GapAnalyzer / GapAnalysis structure from tools/gap_analyzer.py but
operates on entity_report.json output from entity_necromancer-2.py, matching
blobs against visual_schema_categories.json taxonomy-anchored categories.

Architecture constraint: iterate not obliterate — this module wires into the
existing schema and gap_router surfaces without modifying them.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_DEFAULT_SCHEMA_PATH = "Data/profiles/json/visual_schema_categories.json"

# gap_level thresholds (mirror gap_analyzer.py confidence semantics)
_OBSERVED_THRESHOLD  = 0.65
_INFERRED_THRESHOLD  = 0.30


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Data classes — mirror GapAnalysis structure, adapted for visual domain
# ---------------------------------------------------------------------------

@dataclass
class VisualGapAnalysis:
    """Per-entity gap analysis result.

    Fields mirror GapAnalysis from gap_analyzer.py, adapted for blob/visual
    data rather than text tokens.
    """
    entity_category:     str        # best-matching category name (e.g. "TREE_BRANCH")
    taxonomy_node_id:    str        # e.g. "02.04.00"
    confidence_score:    float      # 0.0–1.0 match quality (sum of criteria hits / max)
    articulation:        str        # HINGE_CHAIN / FREE_RIGID / FIXED / FREE
    unrecognized_shapes: list       # entity keys that didn't match any category well
    schema_matches:      list       # [{category, score}] ranked descending
    gap_level:           str        # PRIMITIVE / INFERRED / OBSERVED
    raw_blob:            dict       # the original entity_report entry


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------

class VisualGapAnalyzer:
    """Match entity_report.json blobs against visual_schema_categories.json.

    Scoring per category per blob (each criterion contributes 0.25):
      - aspect_ratio in [min, max]         → +0.25
      - junction_count in [min, max]       → +0.25
      - edge_density in [min, max]         → +0.25
      - requires_blob_contact satisfied    → +0.25

    The category with the highest total score wins.  If best score < 0.1,
    the entity key is added to unrecognized_shapes.

    gap_level:
      confidence >= 0.65  → OBSERVED
      confidence >= 0.30  → INFERRED
      confidence < 0.30   → PRIMITIVE
    """

    def __init__(
        self,
        schema_path: str = _DEFAULT_SCHEMA_PATH,
    ):
        p = Path(schema_path)
        if not p.is_absolute():
            p = _repo_root() / p
        if not p.exists():
            raise FileNotFoundError(
                f"visual_schema_categories.json not found at {p}."
            )
        with open(p, "r") as fh:
            raw = json.load(fh)

        # Store categories dict: {category_name: category_spec}
        self._categories: Dict[str, Dict] = raw.get("categories", {})
        if not self._categories:
            raise ValueError(f"No 'categories' key in schema file {p}.")

        logger.debug(
            "VisualGapAnalyzer loaded %d categories from %s",
            len(self._categories), p,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, entity_report_path: str) -> List[VisualGapAnalysis]:
        """Read entity_report.json and match each entity against schema categories.

        entity_report.json produced by entity_necromancer-2 is a list of dicts.
        Each dict may have the following fields (all optional with safe fallbacks):
          - category / blob_id     → entity key / label
          - aspect_ratio           → float
          - junction_count         → int
          - edge_density           → float
          - neighbor_blobs         → int or list (presence = has blob contact)
          - articulation_guess     → str (optional hint)
          - measurements           → nested dict (used as alternative field source)

        Returns list of VisualGapAnalysis, one per entity in the report.
        """
        p = Path(entity_report_path)
        if not p.exists():
            raise FileNotFoundError(f"entity_report not found at {p}.")
        with open(p, "r") as fh:
            report = json.load(fh)

        if not isinstance(report, list):
            # Some entity_necromancer outputs wrap in {"blobs": [...]}
            report = report.get("blobs", []) if isinstance(report, dict) else [report]

        results: List[VisualGapAnalysis] = []
        for entity in report:
            result = self._analyze_entity(entity)
            results.append(result)

        return results

    def to_gap_router_input(
        self,
        analyses: List[VisualGapAnalysis],
    ) -> List[dict]:
        """Convert VisualGapAnalysis list to gap_router-compatible input.

        Format mirrors what gap_router.route_gaps() / route_gaps() consumers
        expect — a list of slot-style dicts.

        Returns:
            [{"word": category, "taxonomy_node_id": node_id,
              "confidence": score, "gap_level": level}, ...]
        """
        return [
            {
                "word":             a.entity_category,
                "taxonomy_node_id": a.taxonomy_node_id,
                "confidence":       round(a.confidence_score, 4),
                "gap_level":        a.gap_level,
            }
            for a in analyses
        ]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _analyze_entity(self, entity: dict) -> VisualGapAnalysis:
        """Score a single entity blob against all schema categories."""
        # Resolve field values — entity_necromancer-2 may nest in "measurements"
        meas = entity.get("measurements", {}) or {}

        def _get(key: str, default=None):
            """Prefer top-level field, fall back to measurements sub-dict."""
            v = entity.get(key)
            if v is None:
                v = meas.get(key)
            return v if v is not None else default

        aspect_ratio   = float(_get("aspect_ratio",   1.0))
        junction_count = int(float(_get("junction_count", 0)))
        edge_density   = float(_get("edge_density",   0.0))

        # has_blob_contact: entity has neighbor_blobs > 0, or neighbor list non-empty
        nb = _get("neighbor_blobs", 0)
        if isinstance(nb, list):
            has_blob_contact = len(nb) > 0
        else:
            has_blob_contact = int(nb) > 0

        # Score against each category
        scored: List[dict] = []
        for cat_name, cat_spec in self._categories.items():
            score = _score_entity_against_category(
                aspect_ratio, junction_count, edge_density,
                has_blob_contact, cat_spec,
            )
            scored.append({"category": cat_name, "score": score})

        # Sort descending by score
        scored.sort(key=lambda x: -x["score"])

        best = scored[0] if scored else {"category": "UNKNOWN", "score": 0.0}
        best_cat_name  = best["category"]
        best_score     = best["score"]

        # Determine entity key label
        entity_key = (
            entity.get("category")
            or entity.get("blob_id")
            or entity.get("label")
            or "UNKNOWN"
        )

        # unrecognized if best score < 0.1
        unrecognized: list = []
        if best_score < 0.1:
            unrecognized.append(entity_key)

        # Resolve taxonomy info from best-matching category spec
        cat_spec = self._categories.get(best_cat_name, {})
        node_id     = cat_spec.get("taxonomy_node_id", "00.00")
        articulation = cat_spec.get("articulation", "FREE")

        gap_level = _compute_gap_level(best_score)

        return VisualGapAnalysis(
            entity_category=     best_cat_name,
            taxonomy_node_id=    node_id,
            confidence_score=    round(best_score, 4),
            articulation=        articulation,
            unrecognized_shapes= unrecognized,
            schema_matches=      scored,
            gap_level=           gap_level,
            raw_blob=            entity,
        )


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def _in_range(value: float, spec: dict) -> bool:
    """Check value falls within [spec['min'], spec['max']] (inclusive)."""
    lo = spec.get("min")
    hi = spec.get("max")
    if lo is None or hi is None:
        return False
    return float(lo) <= value <= float(hi)


def _score_entity_against_category(
    aspect_ratio:    float,
    junction_count:  int,
    edge_density:    float,
    has_blob_contact: bool,
    cat_spec:        dict,
) -> float:
    """Score a blob against a single category spec.

    Each of 4 criteria contributes 0.25 → max total = 1.0.
    """
    score = 0.0

    if _in_range(aspect_ratio, cat_spec.get("aspect_ratio", {})):
        score += 0.25

    if _in_range(float(junction_count), cat_spec.get("junction_count", {})):
        score += 0.25

    if _in_range(edge_density, cat_spec.get("edge_density", {})):
        score += 0.25

    requires_contact = cat_spec.get("requires_blob_contact", False)
    if requires_contact:
        if has_blob_contact:
            score += 0.25
        # else: criterion not satisfied → no contribution
    else:
        # contact not required → criterion satisfied for free
        score += 0.25

    return round(score, 4)


def _compute_gap_level(confidence: float) -> str:
    """Map confidence score to gap level string."""
    if confidence >= _OBSERVED_THRESHOLD:
        return "OBSERVED"
    if confidence >= _INFERRED_THRESHOLD:
        return "INFERRED"
    return "PRIMITIVE"


# ---------------------------------------------------------------------------
# Smoke-test / CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import tempfile

    _parser = argparse.ArgumentParser(
        description="Visual gap analyzer: match entity_report.json against schema categories"
    )
    _parser.add_argument(
        "--entity-report",
        default=None,
        help="Path to entity_report.json (default: uses built-in synthetic sample)",
    )
    _parser.add_argument(
        "--schema",
        default=_DEFAULT_SCHEMA_PATH,
        help="Path to visual_schema_categories.json",
    )
    _args = _parser.parse_args()

    vga = VisualGapAnalyzer(schema_path=_args.schema)

    if _args.entity_report:
        report_path = _args.entity_report
        own_temp = False
    else:
        # Built-in synthetic sample
        synthetic = [
            {
                "category": "BLOB_0",
                "aspect_ratio": 5.5,
                "junction_count": 3,
                "edge_density": 0.35,
                "neighbor_blobs": 0,
                "articulation_guess": "HINGE_CHAIN",
            },
            {
                "category": "BLOB_1",
                "aspect_ratio": 1.2,
                "junction_count": 1,
                "edge_density": 0.6,
                "neighbor_blobs": 2,
                "articulation_guess": "HINGE_CHAIN",
            },
        ]
        import tempfile as _tmp
        _tf = _tmp.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        json.dump(synthetic, _tf)
        _tf.close()
        report_path = _tf.name
        own_temp = True

    results = vga.analyze(report_path)
    for r in results:
        print(
            f"  entity_category={r.entity_category!r:20s}  "
            f"node_id={r.taxonomy_node_id:12s}  "
            f"confidence={r.confidence_score:.4f}  "
            f"gap_level={r.gap_level}"
        )

    print("\ngap_router input:")
    for entry in vga.to_gap_router_input(results):
        print(" ", entry)

    if own_temp:
        os.unlink(report_path)
