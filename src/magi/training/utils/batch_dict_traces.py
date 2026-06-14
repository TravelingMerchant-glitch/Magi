#!/usr/bin/env python3
"""
batch_dict_traces.py — Batch L1+L2 association extraction from dictionary definitions.

For each dictionary entry:
  1. Use the definition text (first sentence) as query
  2. Run through L1 resolver + L2 associator
  3. Collect per-word axis vectors from real taxonomy node routing
  4. Output: dict_traces.jsonl — one line per word with {word, axis_vector, assocs, nodes}

Usage:
  python tools/batch_dict_traces.py --limit 5000  # process first 5k words
  python tools/batch_dict_traces.py                # process all 102k words
"""

import json, sys, time
from collections import defaultdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent

sys.path.insert(0, str(_REPO / "main" / "src"))
sys.path.insert(0, str(_REPO / "main" / "src" / "dict" / "data"))

from level1_resolver import Level1Resolver
from level2_associator import Level2Associator

DICT_PATH = _REPO / "main" / "src" / "dict" / "data" / "dictionary" / "dictionary_alpha_arrays.json"
OUT_PATH  = _REPO / "main" / "data" / "seed" / "dict_traces.jsonl"

AXES = ["WHAT", "WHERE", "WHEN", "WHY", "WHO", "HOW", "WHICH"]


def load_dict(path: Path) -> dict:
    buckets = json.loads(path.read_text())
    flat = {}
    for b in buckets:
        flat.update(b)
    return flat


def process_word(word: str, definition: str, resolver, associator) -> dict:
    """Run definition text through L1+L2, extract per-word axis vectors."""
    # Use first sentence as query
    query = definition.split(".")[0][:250].strip()
    if len(query) < 10:
        return None

    try:
        bundle = resolver.resolve(query)
        l2 = associator.associate(bundle)
    except Exception:
        return None

    assocs = l2.get("associations", [])
    if not assocs:
        return None

    # Per-word axis vector accumulation
    word_axes = defaultdict(lambda: [0.0] * 7)

    for a in assocs:
        axis = a.get("axis", "")
        if axis not in AXES:
            continue
        ax_idx = AXES.index(axis)
        weight = float(a.get("weight", 0.5))

        for w in (a.get("from", ""), a.get("to", "")):
            w = w.lower().strip()
            if len(w) > 1:
                word_axes[w][ax_idx] += weight

    # Normalize per-word
    for w in word_axes:
        t = sum(word_axes[w]) + 0.001
        word_axes[w] = [v / t for v in word_axes[w]]

    # Axis distribution for THIS definition
    axis_counts = {ax: 0 for ax in AXES}
    for a in assocs:
        ax = a.get("axis", "")
        if ax in axis_counts:
            axis_counts[ax] += 1

    warm_nodes = list(l2.get("warm_state", {}).keys())

    return {
        "word": word,
        "query": query[:100],
        "n_assocs": len(assocs),
        "axis_counts": axis_counts,
        "warm_nodes": warm_nodes,
        "word_axes": dict(word_axes),
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Process first N words")
    parser.add_argument("--output", type=Path, default=OUT_PATH)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    print(f"Loading dictionary: {DICT_PATH}")
    dictionary = load_dict(DICT_PATH)
    items = list(dictionary.items())
    if args.limit:
        items = items[: args.limit]
    print(f"  Processing {len(items):,} words\n")

    resolver = Level1Resolver()
    associator = Level2Associator()

    results = []
    t0 = time.time()
    axis_totals = {ax: 0 for ax in AXES}

    for i, (word, definition) in enumerate(items):
        r = process_word(word, definition, resolver, associator)
        if r is None:
            continue
        results.append(r)
        for ax, c in r["axis_counts"].items():
            axis_totals[ax] += c

        if (i + 1) % 500 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            print(f"  {i+1:,}/{len(items):,} words ({rate:.0f}/s) — {len(results):,} traces")

    elapsed = time.time() - t0
    print(f"\nDone: {len(results):,} traces in {elapsed:.0f}s ({len(items)/elapsed:.0f} words/s)\n")

    # Print axis totals
    total = sum(axis_totals.values())
    print("Global axis distribution:")
    for ax in AXES:
        pct = axis_totals[ax] / max(total, 1) * 100
        bar = "#" * int(pct)
        print(f"  {ax:6s}: {axis_totals[ax]:6d} ({pct:5.1f}%) {bar}")

    if args.dry_run:
        print(f"\nSample:")
        for r in results[:2]:
            print(f"\n  {r['word']}: {r['n_assocs']} assocs")
            print(f"  query: {r['query']}")
            print(f"  axis_counts: {r['axis_counts']}")
            print(f"  sample word_axes: {list(r['word_axes'].items())[:3]}")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"\nWritten: {args.output}")


if __name__ == "__main__":
    main()
