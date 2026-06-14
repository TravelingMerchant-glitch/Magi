"""
Variant registry — maps variant names to their module paths, descriptions, and use cases.

Usage:
    from magi.variants._registry import get_variant, list_variants

    # List all available variants
    variants = list_variants()

    # Get a specific variant class
    TaxonomyGPT = get_variant("taxonomy_gpt")
    model = TaxonomyGPT(TaxonomyGPT.Config(d_model=256, n_layers=4))
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class VariantInfo:
    """Metadata for one preserved experimental variant."""

    name: str
    """Short unique identifier (e.g. "taxonomy_gpt", "brain_moe")."""

    module_path: str
    """Dotted import path within magi.variants (e.g. "magi.variants.taxonomy_gpt")."""

    class_name: str
    """The main class name to instantiate."""

    config_class: str
    """The config dataclass name."""

    lineage: str
    """Source lineage description (e.g. "v003 Alpha-Tax, 2025-05")."""

    description: str
    """One-line description of what the variant does."""

    use_case: str
    """Primary use case for this variant."""

    params_tiny: str
    """Approximate parameter count for the tiny preset."""

    has_ml: bool = True
    """Whether the variant requires torch/ML (vs pure orchestration)."""

    tags: List[str] = field(default_factory=list)
    """Search/filter tags."""


# ── Variant Registry ──────────────────────────────────────────────────────────

VARIANT_REGISTRY: Dict[str, VariantInfo] = {
    "taxonomy_gpt": VariantInfo(
        name="taxonomy_gpt",
        module_path="magi.variants.taxonomy_gpt",
        class_name="TaxonomyGPT",
        config_class="TaxonomyGPTConfig",
        lineage="v003 Alpha-Tax Transformer, 2025-05",
        description="Dense decoder-only transformer with frozen taxonomy cross-attention and R/Y/G gate injection. No compartment MoE.",
        use_case="Domain-constrained QA with hard taxonomy constraints. Fast inference. Ablation baseline vs MoE.",
        params_tiny="~18M",
        has_ml=True,
        tags=["dense", "taxonomy", "cross-attention", "gated", "baseline"],
    ),
    "brain_moe": VariantInfo(
        name="brain_moe",
        module_path="magi.variants.brain_moe",
        class_name="HumanCognitiveModel",
        config_class="MoEConfig",
        lineage="src_000 human_cognitive_template, 2025-05",
        description="Full 8-compartment MoE with SC/FC connectome matrices, developmental gestation, DPM-gated output, G/Y/R coaching.",
        use_case="Compartment ablation studies, connectome analysis, biological-fidelity experiments.",
        params_tiny="~25M",
        has_ml=True,
        tags=["moe", "brain", "compartment", "connectome", "developmental", "coaching"],
    ),
    "cognitive_bus": VariantInfo(
        name="cognitive_bus",
        module_path="magi.variants.cognitive_bus",
        class_name="CognitiveSignalBus",
        config_class="SignalBusConfig",
        lineage="src_001 dictgen cognitive_signal_bus, 2025-05",
        description="40 Hz orchestrator with 8 inference-cycle states, EMA doubt/salience tracking, coaching signal emission. No ML components.",
        use_case="System integration testing, coaching signal verification, state transition validation.",
        params_tiny="N/A",
        has_ml=False,
        tags=["signal-bus", "orchestration", "coaching", "no-ml", "integration-testing"],
    ),
}


# ── Public API ────────────────────────────────────────────────────────────────


def list_variants() -> List[VariantInfo]:
    """Return metadata for all registered variants."""
    return list(VARIANT_REGISTRY.values())


def get_variant_info(name: str) -> Optional[VariantInfo]:
    """Look up variant metadata by name."""
    return VARIANT_REGISTRY.get(name)


def get_variant(name: str, config: Optional[Dict[str, Any]] = None) -> Any:
    """Import and instantiate a variant by name.

    Args:
        name: Variant name (e.g. "taxonomy_gpt", "brain_moe").
        config: Optional config dict passed to the variant's config class.

    Returns:
        An instance of the variant's main class.

    Raises:
        ValueError: If the variant name is not registered.
        ImportError: If the variant's dependencies are missing.
    """
    info = VARIANT_REGISTRY.get(name)
    if info is None:
        available = ", ".join(VARIANT_REGISTRY.keys())
        raise ValueError(
            f"Unknown variant '{name}'. Available: {available}"
        )

    import importlib

    mod = importlib.import_module(info.module_path)
    cls = getattr(mod, info.class_name)
    cfg_cls = getattr(mod, info.config_class)

    if config is not None:
        cfg = cfg_cls(**config)
    else:
        cfg = cfg_cls()

    if info.has_ml:
        return cls(cfg)
    else:
        # Non-ML variants take no config or have different constructor signatures
        return cls()
