#!/usr/bin/env python3
"""
Build 6W1H-Tagged Dataset — reads source datasets, applies interrogative tokenizer,
outputs JSONL with axis_ids + confidence_mask per sequence.

Source datasets (per docs/6w1hDocuments/6w1h Citations.txt):
  WikiText-2/103  → WHAT (identity via NP chunking)
  TREC            → WHAT, WHICH (question classification labels)
  CoNLL-2003      → WHO, WHERE, WHEN (NER labels → axis tags)
  OntoNotes 5.0   → WHO, WHERE, WHEN (broader NER coverage)
  PropBank        → WHY, HOW (SRL labels → axis tags)

Usage:
  python -m magi.scripts.build_6w1h_dataset --datasets wikitext2 --output data/6w1h_train.jsonl
  python -m magi.scripts.build_6w1h_dataset --datasets trec,conll2003,wikitext2 --output data/6w1h_full.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

# ── Add magi to path if running as script ────────────────────────────────────
try:
    from magi.tokenization.interrogative_tokenizer import (
        InterrogativeTokenizer,
        InterrogativeEncoding,
    )
    from magi.utils.runtime_logger import init_runtime_logger
except ImportError:
    # Running as standalone script — add src/ to path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from magi.tokenization.interrogative_tokenizer import (
        InterrogativeTokenizer,
        InterrogativeEncoding,
    )
    from magi.utils.runtime_logger import init_runtime_logger


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset loaders
# ═══════════════════════════════════════════════════════════════════════════════


def load_wikitext(path: Optional[str] = None) -> list[str]:
    """Load WikiText-2 or WikiText-103 as raw text paragraphs.

    WikiText is a standard language modeling benchmark. It has no explicit
    6W1H labels — the rule-based tokenizer assigns WHAT to most nouns,
    WHERE to locations, WHEN to dates, etc.
    """
    if path is None:
        # Try HuggingFace datasets
        try:
            from datasets import load_dataset

            dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
            texts = [
                line.strip()
                for line in dataset["text"]
                if line.strip() and not line.startswith(" =")
            ]
            return texts
        except ImportError:
            print(
                "HuggingFace datasets not available. "
                "Install with: pip install datasets\n"
                "Falling back to sample data."
            )
            return _sample_texts()

    # Load from local file
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def load_trec(path: Optional[str] = None) -> list[dict]:
    """Load TREC question classification dataset.

    TREC has 6 coarse classes that map directly to 6W1H:
      HUMAN → Who, ENTITY/DESCRIPTION → What/Which,
      LOCATION → Where, NUMERIC → When

    Returns list of {"text": question, "label": coarse_class}.
    """
    if path is None:
        try:
            from datasets import load_dataset

            dataset = load_dataset("trec", split="train")
            return [
                {
                    "text": item["text"],
                    "label": item["coarse_label"],  # 0-5 mapping to 6W1H
                }
                for item in dataset
            ]
        except ImportError:
            print("HuggingFace datasets not available. Falling back to sample data.")
            return _sample_questions()
        except Exception as e:
            print(f"TREC load failed: {e}. Falling back to sample data.")
            return _sample_questions()

    # Load from local file (assumes JSONL with "text" and "label" fields)
    items = []
    with open(path) as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


# TREC coarse label → 6W1H axis mapping
TREC_LABEL_TO_AXIS = {
    0: "WHAT",   # ENTITY
    1: "WHAT",   # DESCRIPTION
    2: "WHO",   # HUMAN
    3: "WHERE",  # LOCATION
    4: "WHEN",   # NUMERIC
    5: "WHAT",   # ABBREVIATION (falls to WHAT — identity)
}


def load_conll2003(path: Optional[str] = None) -> list[dict]:
    """Load CoNLL-2003 NER dataset.

    PER/ORG → WHO, LOC → WHERE, DATE/TIME → WHEN.
    Returns list of {"tokens": [...], "ner_tags": [...]}.
    """
    if path is None:
        try:
            from datasets import load_dataset

            dataset = load_dataset("conll2003", split="train")
            items = []
            for item in dataset:
                items.append(
                    {
                        "tokens": item["tokens"],
                        "ner_tags": item["ner_tags"],  # 0-8, mapping below
                    }
                )
            return items
        except ImportError:
            print("HuggingFace datasets not available. Falling back to sample data.")
            return _sample_ner()
        except Exception as e:
            print(f"CoNLL load failed: {e}. Falling back to sample data.")
            return _sample_ner()

    # Load from local CoNLL format
    items = []
    current_tokens = []
    current_tags = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                if current_tokens:
                    items.append(
                        {"tokens": current_tokens, "ner_tags": current_tags}
                    )
                    current_tokens = []
                    current_tags = []
                continue
            parts = line.split()
            if len(parts) >= 4:
                current_tokens.append(parts[0])
                current_tags.append(parts[-1])  # NER tag is last column
    if current_tokens:
        items.append({"tokens": current_tokens, "ner_tags": current_tags})
    return items


# CoNLL NER tag → 6W1H axis
CONLL_NER_TO_AXIS = {
    "B-PER": "WHO",
    "I-PER": "WHO",
    "B-ORG": "WHO",
    "I-ORG": "WHO",
    "B-LOC": "WHERE",
    "I-LOC": "WHERE",
    "B-MISC": "WHAT",
    "I-MISC": "WHAT",
    "O": None,  # No entity — use POS tag
}


# ═══════════════════════════════════════════════════════════════════════════════
# Sample data (fallback when datasets library unavailable)
# ═══════════════════════════════════════════════════════════════════════════════


def _sample_texts() -> list[str]:
    """Small sample texts for testing when real datasets aren't available."""
    return [
        "The cat sat on the mat in London yesterday.",
        "Dr. Smith visited the hospital in Paris last Tuesday.",
        "The company announced record profits for the third quarter.",
        "Scientists discovered a new species of butterfly in the Amazon rainforest.",
        "The temperature reached 35 degrees Celsius in Tokyo on Monday.",
        "President Johnson signed the executive order at the White House.",
        "The ancient manuscript was found in a cave near Jerusalem.",
        "Researchers published their findings in the journal Nature.",
        "The train departed from Platform 3 at precisely noon.",
        "Students from 15 countries attended the conference in Geneva.",
    ] * 100  # 1000 samples for testing


def _sample_questions() -> list[dict]:
    """Sample TREC-like questions."""
    questions = [
        ("What is the capital of France?", "WHAT"),
        ("Who invented the telephone?", "WHO"),
        ("Where is the Great Barrier Reef located?", "WHERE"),
        ("When did World War II end?", "WHEN"),
        ("How does photosynthesis work?", "HOW"),
        ("Why is the sky blue?", "WHY"),
        ("Which planet is closest to the sun?", "WHICH"),
        ("What year was Einstein born?", "WHEN"),
        ("Who wrote Romeo and Juliet?", "WHO"),
        ("Where is the Sahara Desert?", "WHERE"),
    ] * 50  # 500 samples
    return [{"text": q, "label": axis} for q, axis in questions]


def _sample_ner() -> list[dict]:
    """Sample CoNLL-like NER data."""
    return [
        {
            "tokens": ["John", "Smith", "works", "at", "Microsoft", "in", "Seattle", "."],
            "ner_tags": ["B-PER", "I-PER", "O", "O", "B-ORG", "O", "B-LOC", "O"],
        },
        {
            "tokens": ["The", "treaty", "was", "signed", "on", "January", "15", ",", "2020", "."],
            "ner_tags": ["O", "O", "O", "O", "O", "B-MISC", "O", "O", "B-MISC", "O"],
        },
    ] * 100  # 200 samples


# ═══════════════════════════════════════════════════════════════════════════════
# Assembly
# ═══════════════════════════════════════════════════════════════════════════════


def build_dataset(
    tokenizer: InterrogativeTokenizer,
    output_path: Path,
    datasets: list[str],
    max_sequences: Optional[int] = None,
) -> Path:
    """Build a 6W1H-tagged JSONL dataset from source datasets.

    Args:
        tokenizer: Configured InterrogativeTokenizer.
        output_path: Where to write the JSONL file.
        datasets: List of dataset names: "wikitext2", "trec", "conll2003".
        max_sequences: Maximum sequences to include (None = all).

    Returns:
        Path to the output file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0

    with open(output_path, "w") as f:
        for ds_name in datasets:
            ds_name = ds_name.lower().strip()
            print(f"Processing {ds_name}...")

            if ds_name in ("wikitext", "wikitext2", "wikitext103"):
                texts = load_wikitext()
                for text in texts:
                    enc = tokenizer.encode_interrogative(text)
                    f.write(json.dumps(enc.to_dict()) + "\n")
                    total += 1
                    if max_sequences and total >= max_sequences:
                        break

            elif ds_name == "trec":
                items = load_trec()
                for item in items:
                    text = item["text"]
                    label = item.get("label", "WHAT")
                    # Use TREC label as ground-truth axis override
                    axis = (
                        TREC_LABEL_TO_AXIS.get(label, "WHAT")
                        if isinstance(label, int)
                        else label
                    )
                    enc = tokenizer.encode_interrogative(text)
                    # Override axis_ids with TREC label for the WH-word token
                    enc.axis_names[1] = axis  # first token after BOS
                    enc.axis_ids[1] = {"WHAT": 0, "WHERE": 1, "WHEN": 2, "WHY": 3, "WHO": 4, "HOW": 5, "WHICH": 6}[axis]
                    enc.confidence_mask[1] = 0.95  # TREC labels are gold
                    f.write(json.dumps(enc.to_dict()) + "\n")
                    total += 1
                    if max_sequences and total >= max_sequences:
                        break

            elif ds_name in ("conll2003", "conll"):
                items = load_conll2003()
                for item in items:
                    tokens = item["tokens"]
                    ner_tags = item["ner_tags"]
                    text = " ".join(tokens)
                    enc = tokenizer.encode_interrogative(text)

                    # Override axis_ids with CoNLL NER tags
                    for i, tag in enumerate(ner_tags):
                        axis = CONLL_NER_TO_AXIS.get(tag)
                        if axis and i + 1 < len(enc.axis_ids):
                            enc.axis_names[i + 1] = axis  # +1 for BOS
                            enc.axis_ids[i + 1] = {"WHAT": 0, "WHERE": 1, "WHEN": 2, "WHY": 3, "WHO": 4, "HOW": 5, "WHICH": 6}[axis]
                            enc.confidence_mask[i + 1] = 0.95

                    f.write(json.dumps(enc.to_dict()) + "\n")
                    total += 1
                    if max_sequences and total >= max_sequences:
                        break

            if max_sequences and total >= max_sequences:
                break

    print(f"Wrote {total} sequences to {output_path}")
    return output_path


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Build 6W1H-tagged training dataset"
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="wikitext2,trec,conll2003",
        help="Comma-separated dataset names",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/6w1h_train.jsonl",
        help="Output JSONL path",
    )
    parser.add_argument(
        "--max_sequences",
        type=int,
        default=None,
        help="Maximum sequences (default: all)",
    )
    parser.add_argument(
        "--spacy_model",
        type=str,
        default="en_core_web_sm",
        help="spaCy model name",
    )
    args = parser.parse_args()

    logger, tracker = init_runtime_logger("build_6w1h_dataset")

    datasets = [d.strip() for d in args.datasets.split(",")]
    logger.info(f"Datasets: {datasets}")
    logger.info(f"Output: {args.output}")

    tokenizer = InterrogativeTokenizer(spacy_model=args.spacy_model)

    output_path = Path(args.output)
    with tracker.timed_block("build_dataset"):
        path = build_dataset(
            tokenizer=tokenizer,
            output_path=output_path,
            datasets=datasets,
            max_sequences=args.max_sequences,
        )

    summary = tracker.summary()
    logger.info(f"Done. {summary['total_tokens']} tokens in {summary['elapsed_s']:.1f}s")
    tracker.to_json()


if __name__ == "__main__":
    main()
