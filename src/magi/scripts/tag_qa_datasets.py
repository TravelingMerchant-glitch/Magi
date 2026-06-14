#!/usr/bin/env python3
"""
tag_qa_datasets.py — Convert staging QA datasets to 6W1H-tagged training JSONL.

Reads raw QA datasets from staging/import/raw/datasets/, formats each record
into LM-training text, and runs the InterrogativeTokenizer to produce per-token
6W1H axis tags with confidence scores.

Output: data/6w1h_train.jsonl — one JSON object per line with:
  input_ids, tokens, axis_ids, axis_names, confidence_mask, attention_mask

Usage:
  PYTHONPATH=src python3 src/magi/scripts/tag_qa_datasets.py
  PYTHONPATH=src python3 src/magi/scripts/tag_qa_datasets.py --max-records 5000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional


def _find_data_dir() -> Path:
    """Resolve the project root and data directories."""
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent.parent  # scripts -> magi -> src -> root (3 hops)
    return project_root


def format_scienceqa(record: dict) -> str:
    """ScienceQA: question + hint + lecture + answer."""
    question = record.get("question", "")
    hint = record.get("hint", "")
    lecture = record.get("lecture", "")
    solution = record.get("solution", "")
    choices = record.get("choices", [])
    answer_idx = record.get("answer", 0)

    parts = [question]
    if hint:
        parts.append(hint)
    if lecture:
        parts.append(lecture)
    if choices and answer_idx < len(choices):
        answer_text = choices[answer_idx]
        parts.append(f"Answer: {answer_text}")
    if solution:
        parts.append(solution)
    return " ".join(parts)


def format_commonsenseqa(record: dict) -> str:
    """CommonsenseQA: question + choices + answer."""
    question = record.get("question", "")
    choices_data = record.get("choices", {})
    answer_key = record.get("answerKey", "")

    choice_texts = []
    labels = choices_data.get("label", [])
    texts = choices_data.get("text", [])
    for label, text in zip(labels, texts):
        choice_texts.append(f"({label}) {text}")
    answer_text = ""
    for label, text in zip(labels, texts):
        if label == answer_key:
            answer_text = text
            break

    parts = [f"Question: {question}", "Choices: " + " ".join(choice_texts)]
    if answer_text:
        parts.append(f"Answer: {answer_text}")
    return " ".join(parts)


def format_mmlu(record: dict) -> str:
    """MMLU: question + choices + answer."""
    question = record.get("question", "")
    subject = record.get("subject", "")
    choices = record.get("choices", [])
    answer_idx = record.get("answer", 0)

    choice_texts = []
    for i, choice in enumerate(choices):
        choice_texts.append(f"({chr(65+i)}) {choice}")
    answer_text = choices[answer_idx] if answer_idx < len(choices) else ""

    parts = [f"Subject: {subject}. {question}"]
    if choice_texts:
        parts.append(" ".join(choice_texts))
    if answer_text:
        parts.append(f"Answer: {answer_text}")
    return " ".join(parts)


def format_world_history(record: dict) -> str:
    """World History QA: question + answer."""
    question = record.get("question", "")
    answer = record.get("answer", "")
    return f"Question: {question} Answer: {answer}"


def format_psychology(record: dict) -> str:
    """Psychology QA: question + response_j (therapeutic response)."""
    question = record.get("question", "")
    response = record.get("response_j", "")
    return f"Question: {question} Response: {response}"


# ── Dataset registry ────────────────────────────────────────────────────────
DATASETS = [
    {
        "name": "scienceqa",
        "path": "staging/import/raw/datasets/scienceqa_train.jsonl",
        "formatter": format_scienceqa,
        "max_records": None,  # 12,726 records — use all
    },
    {
        "name": "commonsenseqa",
        "path": "staging/import/raw/datasets/commonsense_qa_train.jsonl",
        "formatter": format_commonsenseqa,
        "max_records": None,  # 9,741 records — use all
    },
    {
        "name": "mmlu",
        "path": "staging/import/raw/datasets/mmlu_test.jsonl",
        "formatter": format_mmlu,
        "max_records": 5000,  # 14,042 records — subset for training time
    },
    {
        "name": "world_history",
        "path": "staging/import/raw/datasets/world_history_qa_train.jsonl",
        "formatter": format_world_history,
        "max_records": None,  # 376 records — use all
    },
    {
        "name": "psychology",
        "path": "staging/import/raw/datasets/psychology_train.jsonl",
        "formatter": format_psychology,
        "max_records": None,  # 9,846 records — use all
    },
]


def load_dataset(dataset_info: dict, project_root: Path) -> List[dict]:
    """Load records from a JSONL dataset file."""
    filepath = project_root / dataset_info["path"]
    if not filepath.exists():
        print(f"  [WARN] File not found: {filepath}")
        return []

    records = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    max_records = dataset_info.get("max_records")
    if max_records and len(records) > max_records:
        records = records[:max_records]

    return records


def main():
    parser = argparse.ArgumentParser(description="Tag QA datasets with 6W1H axis labels")
    parser.add_argument(
        "--max-records", type=int, default=None,
        help="Global cap on records per dataset (overrides per-dataset defaults)",
    )
    parser.add_argument(
        "--output", type=str, default="data/6w1h_train.jsonl",
        help="Output path for tagged JSONL",
    )
    parser.add_argument(
        "--max-length", type=int, default=128,
        help="Maximum token length per sequence (truncation)",
    )
    args = parser.parse_args()

    project_root = _find_data_dir()
    output_path = project_root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Import tokenizer (needs spaCy)
    sys.path.insert(0, str(project_root / "src"))
    from magi.tokenization.interrogative_tokenizer import InterrogativeTokenizer

    tokenizer = InterrogativeTokenizer(vocab_size=4096)
    print(f"Tokenizer initialized: vocab_size={tokenizer.vocab_size}")

    total_records = 0
    total_tagged = 0
    total_tokens = 0
    total_oov = 0
    axis_counter = Counter()
    skipped_empty = 0

    with open(output_path, "w") as out_f:
        for ds_info in DATASETS:
            print(f"\nProcessing {ds_info['name']}...")
            records = load_dataset(ds_info, project_root)

            if args.max_records and len(records) > args.max_records:
                records = records[: args.max_records]

            print(f"  Loaded {len(records)} records")
            total_records += len(records)

            for i, record in enumerate(records):
                try:
                    text = ds_info["formatter"](record)
                except Exception:
                    continue

                if not text or not text.strip():
                    skipped_empty += 1
                    continue

                try:
                    encoding = tokenizer.encode_interrogative(
                        text, max_length=args.max_length, truncation=True,
                    )
                except Exception:
                    skipped_empty += 1
                    continue

                if not encoding.input_ids:
                    skipped_empty += 1
                    continue

                # Count OOVs (UNK = 3)
                oov_count = sum(1 for tid in encoding.input_ids if tid == 3)
                total_oov += oov_count

                # Axis distribution
                for name in encoding.axis_names:
                    axis_counter[name] += 1

                data = encoding.to_dict()
                data["source_dataset"] = ds_info["name"]
                out_f.write(json.dumps(data) + "\n")
                total_tagged += 1
                total_tokens += len(encoding.input_ids)

                if (i + 1) % 2000 == 0:
                    print(f"  ... {i+1}/{len(records)} records tagged")

            print(
                f"  Done: {total_tagged} tagged so far, "
                f"{total_tokens} total tokens, "
                f"{total_oov} OOV tokens ({100*total_oov/max(1,total_tokens):.1f}%)"
            )

    print(f"\n{'='*60}")
    print(f"Tagging complete: {total_tagged} records → {output_path}")
    print(f"Total tokens: {total_tokens:,}")
    print(f"OOV rate: {100*total_oov/max(1,total_tokens):.1f}%")
    print(f"Skipped (empty/error): {skipped_empty}")
    print(f"\nAxis distribution:")
    for axis, count in axis_counter.most_common():
        print(f"  {axis}: {count:,} ({100*count/max(1,sum(axis_counter.values())):.1f}%)")
    print(f"\nVocabulary: {len(tokenizer._word_to_id)} unique words")


if __name__ == "__main__":
    main()
