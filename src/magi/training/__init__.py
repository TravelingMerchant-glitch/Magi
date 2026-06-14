"""
Training — full pipeline for fine-tuning, dataset generation, GGUF export, and evaluation.

Pre-existing utilities (from experiments/v003 and dictgen lineages):

  Core pipeline:
    training/utils/gguf/training_engine.py    — CPU/GPU training with Unsloth or standard Transformers
    training/utils/gguf/train_with_unsloth.py — Fast LoRA fine-tuning via Unsloth
    training/utils/gguf/evaluation_engine.py  — Post-training evaluation

  Data generation:
    training/utils/sixw1h_dataset_gen.py      — 6W1H training pairs from taxonomy nodes
    training/utils/generate_think_traces.py   — Think trace generation from gap analysis
    training/utils/traces_to_training.py      — Convert traces to training pairs
    training/utils/gap_analyzer.py            — Gap analysis (66KB, comprehensive)

  GGUF export:
    training/utils/gguf/convert_hf_to_gguf.py     — HF → GGUF conversion
    training/utils/gguf/export_base_to_gguf.py    — Base model export
    training/utils/gguf/merge_and_export.py       — Merge + export pipeline
    training/utils/gguf/gguf_context_translator.py — GGUF context translation
    training/utils/gguf/safe_convert_hf_to_gguf.py — Safe conversion wrapper

  Utilities:
    training/utils/common_structures.py       — Common data structures
    training/utils/batch_dict_traces.py       — Batch dictionary tracing
    training/utils/xp_calculator.py           — Experience point calculator
    training/utils/gguf_consistency_check.py  — GGUF consistency validation
    training/utils/test_rag_inference.py      — RAG inference testing

  Visualization:
    training/utils/visual/brain_viz.py        — Brain compartment visualization
    training/utils/visual/entity_necromancer.py — Entity relationship visualization
    training/utils/visual/sprite_ingest.py    — Sprite/image ingestion
    training/utils/visual/image_inference_bridge.py — Image→model bridge

CPU training note:
  Unsloth requires GPU at import time, but training_engine.py gracefully falls
  back to standard HuggingFace Transformers when Unsloth is unavailable.
  Set UNSLOTH_CPU=1 or rely on the fallback path for CPU-only training.
"""

# Re-export commonly used utilities
try:
    from magi.training.utils.common_structures import *  # noqa: F403
except ImportError:
    pass
