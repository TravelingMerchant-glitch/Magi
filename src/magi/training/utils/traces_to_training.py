#!/usr/bin/env python3
"""
traces_to_training.py — Convert think_cycle traces into axis-labeled training data.

Each association from think_traces_v001.jsonl becomes one training sample:
  {text: "<snippet>", axis: "WHAT", gold_node: "02.04.01", term: "biology"}

The snippet provides context. The axis label feeds oracle warmup (MoE gate routing).
The term and gold_node ground the association in taxonomy.

Usage:
  python tools/traces_to_training.py
  python tools/traces_to_training.py --max-samples 1000
"""

import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent

_TRACES_PATH = _REPO / "main" / "data" / "seed" / "think_traces_v001.jsonl"
_OUT_PATH    = _REPO / "main" / "data" / "seed" / "axis_pairs_v001.jsonl"


def load_traces(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def traces_to_training(traces: list[dict], max_per_axis: int = None) -> list[dict]:
    """
    Convert each association into a training sample.

    Returns list of {text, axis, gold_node, term, weight}.
    """
    samples = []
    axis_counts = {ax: 0 for ax in ["WHAT","WHERE","WHEN","WHY","WHO","HOW","WHICH"]}

    for trace in traces:
        term = trace.get("term", "")
        warm_nodes = trace.get("warm_nodes", [])
        gold_node = warm_nodes[0] if warm_nodes else ""

        axis_links = trace.get("axis_links", {})
        for axis, links in axis_links.items():
            if max_per_axis and axis_counts.get(axis, 0) >= max_per_axis:
                continue

            for link in links:
                if max_per_axis and axis_counts.get(axis, 0) >= max_per_axis:
                    break

                snippet = link.get("snippet", "")
                if len(snippet) < 10:
                    continue

                samples.append({
                    "text": snippet,
                    "axis": axis,
                    "gold_node": gold_node,
                    "term": term,
                    "weight": float(link.get("weight", 0.5)),
                    "from_word": link.get("from", ""),
                    "to_word": link.get("to", ""),
                })
                axis_counts[axis] = axis_counts.get(axis, 0) + 1

    return samples


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Convert think_cycle traces to training data")
    parser.add_argument("--traces", type=Path, default=_TRACES_PATH, help="Input traces JSONL")
    parser.add_argument("--output", type=Path, default=_OUT_PATH, help="Output training JSONL")
    parser.add_argument("--max-per-axis", type=int, default=None,
                        help="Cap samples per axis for balance")
    parser.add_argument("--dry-run", action="store_true", help="Print stats, don't write")
    args = parser.parse_args()

    print(f"Loading traces: {args.traces}")
    traces = load_traces(args.traces)
    print(f"  {len(traces)} traces")

    samples = traces_to_training(traces, max_per_axis=args.max_per_axis)
    print(f"  {len(samples)} training samples")

    axis_counts = {}
    for s in samples:
        ax = s["axis"]
        axis_counts[ax] = axis_counts.get(ax, 0) + 1

    print(f"\n  Per-axis samples:")
    for ax in ["WHAT","WHERE","WHEN","WHY","WHO","HOW","WHICH"]:
        count = axis_counts.get(ax, 0)
        bar = "#" * max(1, count // 50)
        print(f"    {ax:6s}: {count:5d} {bar}")

    if args.dry_run:
        print(f"\n─── Sample training entries ───")
        for s in samples[:3]:
            print(f"\n  text: {s['text'][:100]}")
            print(f"  axis: {s['axis']}  term: {s['term']}  node: {s['gold_node']}")
            print(f"  from: {s['from_word']}  to: {s['to_word']}  w: {s['weight']}")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    print(f"\nWritten to {args.output}")


if __name__ == "__main__":
    main()
