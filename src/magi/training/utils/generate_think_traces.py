#!/usr/bin/env python3
"""
generate_think_traces.py — Batch-run L1+L2 on dictionary terms to produce
6W1H association data for embedding initialization.

The L2 associator produces per-axis word→word links (cross_ref, shared) with
snippets and weights. These traces encode which words associate at which axes
via which taxonomy nodes — the foundation for initializing embeddings with
6W1H structure BEFORE training.

Output: think_traces_v001.jsonl — one JSON line per query with:
  - terms, entity words, axis associations, warm nodes

Usage:
  python tools/generate_think_traces.py --samples 500
"""

import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent

sys.path.insert(0, str(_REPO / "main" / "src"))
sys.path.insert(0, str(_REPO / "main" / "src" / "dict" / "data"))

from level1_resolver import Level1Resolver
from level2_associator import Level2Associator

_DICT_PATH = _REPO / "main" / "src" / "dict" / "data" / "dictionary" / "dictionary.json"
_OUT_PATH  = _REPO / "main" / "data" / "seed" / "think_traces_v001.jsonl"

AXIS_NAMES = ["WHAT", "WHERE", "WHEN", "WHY", "WHO", "HOW", "WHICH"]


def load_dictionary(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def extract_trace(term: str, definition: str, resolver: Level1Resolver,
                  associator: Level2Associator) -> dict:
    """
    Run a dictionary term through L1+L2, extract per-axis association data.
    """
    # Use the definition text as the query — L2 needs multi-word input
    # to find cross-entity associations. Single terms produce almost no links.
    first_sentence = definition.split('.')[0][:200]
    query = first_sentence if len(first_sentence) > 10 else f"what is {term}"

    try:
        bundle = resolver.resolve(query)
        l2 = associator.associate(bundle)
    except Exception:
        return None

    # Entities (words resolved to taxonomy nodes)
    entities = l2.get("entities", [])
    entity_words = [e.get("word", "") for e in entities] if isinstance(entities, list) else []

    # Per-axis associations: each is {from, to, axis, type, snippet, weight}
    associations = l2.get("associations", [])
    if not isinstance(associations, list):
        associations = []

    # Group by axis
    axis_links = {ax: [] for ax in AXIS_NAMES}
    for a in associations:
        axis = a.get("axis", "")
        if axis in axis_links:
            axis_links[axis].append({
                "from": a.get("from", ""),
                "to": a.get("to", ""),
                "type": a.get("type", "cross_ref"),
                "weight": float(a.get("weight", 0.5)),
                "snippet": a.get("snippet", ""),
            })

    # Warm-started taxonomy nodes
    warm_nodes = list(l2.get("warm_state", {}).keys()) if isinstance(l2.get("warm_state"), dict) else []

    # Skip terms with no associations
    n_links = sum(len(links) for links in axis_links.values())
    if n_links == 0:
        return None

    return {
        "term": term,
        "definition": definition[:200],
        "query": query,
        "entity_words": entity_words,
        "warm_nodes": warm_nodes,
        "n_links": n_links,
        "axis_links": {ax: links for ax, links in axis_links.items() if links},
    }


def generate_traces(dictionary: dict, resolver, associator,
                    max_samples: int = None, axis_filter: str = None) -> list[dict]:
    traces = []
    items = list(dictionary.items())
    if max_samples:
        items = items[:max_samples]

    for i, (term, definition) in enumerate(items):
        if i % 100 == 0:
            print(f"  ... {i}/{len(items)} terms, {len(traces)} traces", flush=True)

        trace = extract_trace(term, definition, resolver, associator)
        if trace is None:
            continue
        if axis_filter and axis_filter not in trace.get("axis_links", {}):
            continue
        traces.append(trace)

    return traces


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate 6W1H association traces from dictionary")
    parser.add_argument("--samples", type=int, default=None, help="Process first N terms")
    parser.add_argument("--axis", type=str, default=None, choices=AXIS_NAMES, help="Filter to axis")
    parser.add_argument("--output", type=Path, default=_OUT_PATH, help="Output JSONL path")
    parser.add_argument("--dry-run", action="store_true", help="Print samples, don't write")
    args = parser.parse_args()

    print(f"Loading dictionary: {_DICT_PATH}")
    dictionary = load_dictionary(_DICT_PATH)
    print(f"  {len(dictionary):,} entries")

    print("Initializing L1 resolver + L2 associator...")
    resolver = Level1Resolver()
    associator = Level2Associator()

    n = args.samples or len(dictionary)
    print(f"Generating traces for {n} terms...")
    traces = generate_traces(dictionary, resolver, associator,
                             max_samples=args.samples, axis_filter=args.axis)

    print(f"\nGenerated {len(traces)} traces")
    total_links = sum(t["n_links"] for t in traces)
    print(f"  Total associations: {total_links}")

    axis_counts = {ax: 0 for ax in AXIS_NAMES}
    total_links_per_axis = {ax: 0 for ax in AXIS_NAMES}
    for t in traces:
        for ax in AXIS_NAMES:
            if ax in t.get("axis_links", {}):
                axis_counts[ax] += 1
                total_links_per_axis[ax] += len(t["axis_links"][ax])

    print(f"  Per-axis coverage:")
    for ax in AXIS_NAMES:
        print(f"    {ax:6s}: {axis_counts[ax]:5d} traces, {total_links_per_axis[ax]:5d} links")

    if args.dry_run:
        print("\n─── Sample traces ───")
        for t in traces[:3]:
            print(f"\n  [{t['term']}] entities={t['entity_words'][:5]}, warm_nodes={len(t['warm_nodes'])}")
            for ax, links in sorted(t["axis_links"].items()):
                print(f"    [{ax}] {len(links)} links: {links[0]['from']} --> {links[0]['to']} ({links[0]['type']}, w={links[0]['weight']})")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for t in traces:
            f.write(json.dumps(t) + "\n")
    print(f"\nWritten to {args.output}")


if __name__ == "__main__":
    main()
