"""
Magi — HUM-GPT × 6W1H

Hippocampal Unified Memory for Generative Pre-trained Transformers.

A biologically-inspired, interrogative-grounded Transformer architecture pairing
a fast hippocampal episodic indexer with a slow cortical generative model,
organized around the 6W1H (What, Where, When, Why, Who, How, Which)
interrogative framework.

Subpackages:
    config          — Configuration classes and canonical path resolution
    variants        — Preserved standalone experimental variants
    model           — HUM-GPT model architecture (HF-compatible)
    tokenization    — Interrogative tokenizer with WH-tagging
    trust           — Trust-gated axiomatic engine (G/Y/R assertions)
    engine          — Deterministic state engine (X→Y→Z recursive cycle)
    signal_bus      — 40 Hz cognitive signal bus and coaching signals
    memory          — Episodic store, replay buffer, consolidation
    differential    — Predictive coding (PriorStore, SurpriseTracker)
    curriculum      — Developmental staging controller
    training        — Live compactor, Unsloth wrapper, curriculum dataset
    gating          — RYG gate, SixW1H router, L1/L2 gating
    utils           — EMA tracker, circadian clock, runtime logger
    scripts         — CLI entry points (magi-train, magi-eval, build_6w1h_dataset)
"""

__version__ = "0.1.0.dev0"

# ---------------------------------------------------------------------------
# Canonical paths (convenience re-export from magi.config)
# ---------------------------------------------------------------------------

from magi.config import (  # noqa: E402, F401
    BUILD_DIR,
    CHECKPOINT_DIR,
    CONFIG_DIR,
    CONLLU_DIR,
    CURRICULUM_CONFIG_DIR,
    DATA_DIR,
    DOCS_DIR,
    EXAMPLES_DIR,
    JOURNAL_DIR,
    LEGACY_DIR,
    LOG_DIR,
    ORIGIN_DIR,
    OUTPUT_DIR,
    PRESETS_DIR,
    TAXONOMY_DIR,
)

# ---------------------------------------------------------------------------
# Shared types (available at package level)
# ---------------------------------------------------------------------------

from magi.types import CompartmentID  # noqa: E402, F401

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__ = [
    "__version__",
    # Canonical paths
    "CONFIG_DIR",
    "PRESETS_DIR",
    "CURRICULUM_CONFIG_DIR",
    "DATA_DIR",
    "TAXONOMY_DIR",
    "CONLLU_DIR",
    "BUILD_DIR",
    "OUTPUT_DIR",
    "CHECKPOINT_DIR",
    "JOURNAL_DIR",
    "LOG_DIR",
    "LEGACY_DIR",
    "ORIGIN_DIR",
    "DOCS_DIR",
    "EXAMPLES_DIR",
    # Types
    "CompartmentID",
]
