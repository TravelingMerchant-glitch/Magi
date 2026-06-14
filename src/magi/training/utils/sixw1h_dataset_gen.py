#!/usr/bin/env python3
"""
sixw1h_dataset_gen.py — Generate taxonomy-grounded 6W1H training pairs for gap nodes.

Reads gap_graph.json to find high-priority nodes, then traverses the 6W1H axis
dependency order (WHAT→WHERE→WHEN→WHY→WHO→HOW→WHICH) at configurable depth to
generate (text, dict_node, axis, depth) training pairs grounded in node
attribute_potentials, oral_verb_map, and description.

Output: main/data/seed/gap_dataset_vNNN.jsonl (append-safe)

Usage:
    python3 tools/sixw1h_dataset_gen.py
    python3 tools/sixw1h_dataset_gen.py --depth 2 --top 50 --version v002
    python3 tools/sixw1h_dataset_gen.py --all-nodes  # generate for all 435 nodes

Dataset format (each line):
    {
      "text":       "<question or prompt for routing>",
      "dict_node":  "04.04.03",
      "dict_name":  "Syntax",
      "axis":       "WHAT",
      "depth":      1,
      "source":     "sixw1h_gen",
      "node_path":  "human_sciences.linguistics.03_syntax",
      "embed_gap":  0.9675,
      "route_gap":  0.8444,
      "priority":   0.6321
    }
"""

from __future__ import annotations

import argparse
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_SANDBOX = Path(__file__).resolve().parent.parent
_BUILD   = _SANDBOX / "main" / "build"
_DIST    = _SANDBOX / "main" / "dist"
_SEED    = _SANDBOX / "main" / "data" / "seed"
_AUDIT   = _DIST / "audit"

# 6W1H axis order: L1 (grounding) → L2 (derivation)
# WHAT/WHERE/WHEN are L1 grounding axes; WHY/WHO/HOW/WHICH are L2 derivation
AXIS_ORDER = ["WHAT", "WHERE", "WHEN", "WHY", "WHO", "HOW", "WHICH"]

# Per-axis question templates (varied for robustness)
# {name} = node name, {desc} = first clause of description, {attr} = attribute key
TEMPLATES: Dict[str, List[str]] = {
    "WHAT": [
        "What is {name}?",
        "What does {name} refer to in {section}?",
        "What concept is described as: {desc}?",
        "What field covers {attr}?",
        "Define {name}.",
    ],
    "WHERE": [
        "Where does {name} apply?",
        "In what domain is {name} studied?",
        "Where can {attr} be observed in relation to {name}?",
        "Which domain contains {name}?",
        "In what context does {name} occur?",
    ],
    "WHEN": [
        "When does {name} become relevant?",
        "Under what conditions does {attr} manifest in {name}?",
        "When would you invoke {name} in analysis?",
        "At what stage does {name} emerge?",
        "When is {name} typically studied?",
    ],
    "WHY": [
        "Why is {name} important?",
        "Why does {attr} matter in {name}?",
        "What is the significance of {name} in {section}?",
        "Why study {name}?",
        "What purpose does {name} serve?",
    ],
    "WHO": [
        "Who works with {name}?",
        "Who studies {name}?",
        "Which researchers focus on {attr} in {name}?",
        "Who applies knowledge of {name}?",
        "Which practitioners use {name}?",
    ],
    "HOW": [
        "How does {name} work?",
        "How is {attr} measured or assessed in {name}?",
        "How does {name} relate to {section}?",
        "Explain the mechanism of {name}.",
        "How is {name} applied in practice?",
    ],
    "WHICH": [
        "Which property best characterizes {name}?",
        "Which aspect of {name} is most distinctive?",
        "Which of these describes {name}: {attr} or another property?",
        "Which {section} concept is defined by {attr}?",
        "Which node covers {desc}?",
    ],
}


def _first_sentence(text: str) -> str:
    """Extract first meaningful clause from description."""
    text = text.strip()
    for sep in [".", ";", " covering", " focusing", " inheriting"]:
        idx = text.find(sep)
        if idx > 20:
            return text[:idx].strip()
    return text[:80].strip()


def _pick_attr(node: dict) -> str:
    """Pick a representative attribute_potential key for use in templates."""
    attrs = node.get("attribute_potentials") or {}
    if attrs:
        # Prefer keys that look like human-readable properties
        keys = [k for k in attrs if len(k) > 4 and "_" in k]
        if keys:
            return keys[0].replace("_", " ")
        all_keys = list(attrs.keys())
        if all_keys:
            return all_keys[0].replace("_", " ")
    return node.get("name", "").lower()


def _section_label(node: dict) -> str:
    """Short section/domain label from path."""
    path = node.get("path") or node.get("section") or ""
    parts = path.split(".")
    if parts:
        return parts[0].replace("_", " ")
    return node.get("section", "the field").replace("_", " ")


def _oral_phrase(node: dict, axis: str) -> Optional[str]:
    """Pick a phrase from oral_verb_map for this axis if available."""
    ovm = node.get("oral_verb_map") or {}
    # oral_verb_map keys are trust levels; values are dicts with gap/unknown/full
    for trust_level in ["OBSERVED", "INFERRED", "PRIMITIVE"]:
        level = ovm.get(trust_level)
        if isinstance(level, dict):
            phrase = level.get("full") or level.get("gap")
            if phrase:
                return phrase
    return None


def _fill_template(template: str, node: dict) -> str:
    """Fill a template string with node fields."""
    name    = node.get("name", "unknown")
    desc    = _first_sentence(node.get("description", ""))
    attr    = _pick_attr(node)
    section = _section_label(node)
    return (
        template
        .replace("{name}", name)
        .replace("{desc}", desc)
        .replace("{attr}", attr)
        .replace("{section}", section)
    )


def _generate_for_node(
    node_id: str,
    node: dict,
    gap_info: dict,
    depth: int,
    node_table: dict,
    rng: random.Random,
) -> List[dict]:
    """Generate training pairs for one node at given depth."""
    pairs: List[dict] = []

    base_fields = {
        "dict_node":    node_id,
        "dict_name":    node.get("name", ""),
        "source":       "sixw1h_gen",
        "node_path":    node.get("path", ""),
        "embed_gap":    gap_info.get("embed_gap"),
        "route_gap":    gap_info.get("route_gap"),
        "salience_gap": gap_info.get("salience_gap"),
        "priority":     gap_info.get("priority_score"),
    }

    # Depth 1: single-hop questions about this node
    for axis in AXIS_ORDER:
        templates = TEMPLATES[axis]
        tmpl = rng.choice(templates)
        text = _fill_template(tmpl, node)

        # Occasionally append oral_verb_map phrase as context
        if rng.random() < 0.3:
            phrase = _oral_phrase(node, axis)
            if phrase:
                text = f"{text} ({phrase})"

        pairs.append({
            "text":  text,
            "axis":  axis,
            "depth": 1,
            **base_fields,
        })

    if depth < 2:
        return pairs

    # Depth 2: two-hop chain — relate this node to its parent or a child
    parent_id = node.get("inherits_from")
    if isinstance(parent_id, list):
        parent_id = parent_id[0] if parent_id else None
    if isinstance(parent_id, str) and parent_id in node_table:
        parent = node_table[parent_id]
        parent_name = parent.get("name", parent_id)
        node_name   = node.get("name", node_id)

        # L1 → L2 dependency: WHAT about parent + HOW → child
        pairs.append({
            "text": (
                f"If you understand {parent_name}, "
                f"how does {node_name} extend or specialise it?"
            ),
            "axis":  "HOW",
            "depth": 2,
            **base_fields,
        })
        pairs.append({
            "text": (
                f"What distinguishes {node_name} from the broader concept of "
                f"{parent_name}?"
            ),
            "axis":  "WHICH",
            "depth": 2,
            **base_fields,
        })

    # Depth 2: relate to contributed nodes (downstream concepts)
    contributes = node.get("contributes_to") or []
    if isinstance(contributes, str):
        contributes = [contributes]
    for target_id in contributes[:2]:
        if target_id in node_table:
            target = node_table[target_id]
            target_name = target.get("name", target_id)
            node_name   = node.get("name", node_id)
            pairs.append({
                "text":  f"Why does {node_name} contribute to {target_name}?",
                "axis":  "WHY",
                "depth": 2,
                **base_fields,
            })

    if depth < 3:
        return pairs

    # Depth 3: cross-domain pair via shared attribute_potential key
    my_attrs  = set((node.get("attribute_potentials") or {}).keys())
    node_name = node.get("name", node_id)
    for other_id, other in node_table.items():
        if other_id == node_id:
            continue
        other_attrs = set((other.get("attribute_potentials") or {}).keys())
        shared = my_attrs & other_attrs
        if shared:
            shared_attr = next(iter(shared)).replace("_", " ")
            other_name  = other.get("name", other_id)
            pairs.append({
                "text": (
                    f"Both {node_name} and {other_name} involve {shared_attr}. "
                    f"What role does {shared_attr} play in {node_name}?"
                ),
                "axis":  "WHY",
                "depth": 3,
                **base_fields,
            })
            break  # one cross-domain pair per node at depth 3

    return pairs


def generate_dataset(
    gap_graph_path: Path,
    node_table_path: Path,
    output_path: Path,
    top_n: int = 50,
    depth: int = 2,
    all_nodes: bool = False,
    min_priority: float = 0.0,
    seed: int = 42,
) -> Path:
    _SEED.mkdir(parents=True, exist_ok=True)

    gap_graph   = json.loads(gap_graph_path.read_text())
    node_table  = json.loads(node_table_path.read_text())
    rng         = random.Random(seed)

    # Select target nodes
    if all_nodes:
        targets = [(nid, gap_graph[nid]) for nid in gap_graph]
    else:
        scored = [
            (nid, v) for nid, v in gap_graph.items()
            if v.get("priority_score") is not None and v["priority_score"] >= min_priority
        ]
        targets = sorted(scored, key=lambda x: x[1]["priority_score"], reverse=True)[:top_n]

    print(f"  Target nodes: {len(targets)}  (depth={depth}  all_nodes={all_nodes})")

    # Load existing output to avoid duplicates
    existing_pairs: set[Tuple[str, str, str, int]] = set()
    if output_path.exists():
        for line in output_path.read_text().strip().splitlines():
            try:
                r = json.loads(line)
                key = (r.get("text", ""), r.get("dict_node", ""), r.get("axis", ""), r.get("depth", 0))
                existing_pairs.add(key)
            except Exception:
                pass

    new_pairs: List[dict] = []
    skipped = 0

    for node_id, gap_info in targets:
        node = node_table.get(node_id)
        if not node:
            continue

        pairs = _generate_for_node(node_id, node, gap_info, depth, node_table, rng)
        for p in pairs:
            key = (p["text"], p["dict_node"], p["axis"], p["depth"])
            if key in existing_pairs:
                skipped += 1
                continue
            new_pairs.append(p)
            existing_pairs.add(key)

    # Write (append)
    with open(output_path, "a", encoding="utf-8") as f:
        for p in new_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"  New pairs written : {len(new_pairs)}")
    print(f"  Skipped (exist)   : {skipped}")
    print(f"  Output            : {output_path}")

    # Stats
    axis_counts: Dict[str, int] = {}
    depth_counts: Dict[int, int] = {}
    for p in new_pairs:
        axis_counts[p["axis"]]  = axis_counts.get(p["axis"], 0) + 1
        depth_counts[p["depth"]] = depth_counts.get(p["depth"], 0) + 1

    print(f"  By axis  : { {k: axis_counts[k] for k in AXIS_ORDER if k in axis_counts} }")
    print(f"  By depth : {dict(sorted(depth_counts.items()))}")

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Generate 6W1H training pairs for gap nodes"
    )
    parser.add_argument("--gap-graph",  default=None, help="Path to gap_graph.json")
    parser.add_argument("--node-table", default=None, help="Path to node_table.json")
    parser.add_argument("--output",     default=None, help="Output JSONL path")
    parser.add_argument("--version",    default="v001", help="Dataset version tag (default: v001)")
    parser.add_argument("--depth",      type=int, default=2, help="Traversal depth 1-3 (default: 2)")
    parser.add_argument("--top",        type=int, default=50, help="Top-N gap nodes (default: 50)")
    parser.add_argument("--min-priority", type=float, default=0.0, help="Min priority score filter")
    parser.add_argument("--all-nodes",  action="store_true", help="Generate for all 435 nodes")
    parser.add_argument("--seed",       type=int, default=42, help="Random seed for template selection")
    args = parser.parse_args()

    gap_graph_path  = Path(args.gap_graph)  if args.gap_graph  else _AUDIT / "gap_graph.json"
    node_table_path = Path(args.node_table) if args.node_table else _DIST / "build_v002" / "node_table.json"
    output_path     = Path(args.output)     if args.output     else _SEED / f"gap_dataset_{args.version}.jsonl"

    print("=" * 72)
    print("  sixw1h_dataset_gen — 6W1H training pair generator")
    print("=" * 72)
    print(f"  Gap graph   : {gap_graph_path}")
    print(f"  Node table  : {node_table_path}")
    print(f"  Output      : {output_path}")
    print(f"  Depth       : {args.depth}")
    print(f"  Top-N       : {'all' if args.all_nodes else args.top}")
    print()

    out = generate_dataset(
        gap_graph_path  = gap_graph_path,
        node_table_path = node_table_path,
        output_path     = output_path,
        top_n           = args.top,
        depth           = args.depth,
        all_nodes       = args.all_nodes,
        min_priority    = args.min_priority,
        seed            = args.seed,
    )

    # Show a few samples
    lines = out.read_text().strip().splitlines()
    print(f"\n  Total lines in output: {len(lines)}")
    print("\n  Sample pairs:")
    for line in lines[:4]:
        r = json.loads(line)
        print(f"    [{r['axis']:5} d{r['depth']}] {r['text'][:80]!r}")
        print(f"            → {r['dict_node']} ({r['dict_name']}) priority={r['priority']}")

    print("\n  Done.")


if __name__ == "__main__":
    main()
