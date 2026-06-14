"""
Preserved standalone experimental variants.

Each variant is a self-contained module that shares NO code with the canonical
model (magi.model.modeling_hum_gpt). Variants are preserved as-is from their
source lineages with minimal adaptation (import path fixes, modernization).

They serve as:
  1. Reference implementations for the canonical model's design
  2. Ablation baselines (dense vs MoE, with vs without taxonomy)
  3. Standalone tools (cognitive signal bus can run without any ML)

Usage:
    from magi.variants import get_variant, list_variants

    for v in list_variants():
        print(f"{v.name}: {v.description}")

    model = get_variant("taxonomy_gpt", config={"d_model": 256, "n_layers": 4})
"""

from __future__ import annotations

from magi.variants._registry import (
    VARIANT_REGISTRY,
    VariantInfo,
    get_variant,
    get_variant_info,
    list_variants,
)

__all__ = [
    "VARIANT_REGISTRY",
    "VariantInfo",
    "get_variant",
    "get_variant_info",
    "list_variants",
]
