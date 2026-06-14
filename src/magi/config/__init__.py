"""
Configuration subpackage for the Magi package.

This __init__ provides canonical path resolution (the single source of truth
for all filesystem paths) and re-exports configuration classes.

Usage:
    from magi.config import CONFIG_DIR, DATA_DIR, BUILD_DIR
    from magi.config import get_preset_path, get_taxonomy_path

Environment variables:
    MAGI_HOME: Override the repository root (default: auto-detect)
    MAGI_DATA_DIR: Override data directory
    MAGI_OUTPUT_DIR: Override output directory
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Root resolution
# ---------------------------------------------------------------------------

# The config package directory (src/magi/config/)
_CONFIG_DIR = Path(__file__).resolve().parent

# The magi package directory (src/magi/)
_PACKAGE_ROOT = _CONFIG_DIR.parent

# The repository root (Magi/) — two levels up from src/magi/
# Override with MAGI_HOME environment variable
_REPO_ROOT = Path(os.environ.get("MAGI_HOME", _PACKAGE_ROOT.parent.parent))

# ---------------------------------------------------------------------------
# Config paths
# ---------------------------------------------------------------------------

CONFIG_DIR = _REPO_ROOT / "configs"
"""Machine-readable YAML/JSON configuration files."""

PRESETS_DIR = CONFIG_DIR / "presets"
"""Model size presets (tiny.yaml, small.yaml, base.yaml)."""

CURRICULUM_CONFIG_DIR = CONFIG_DIR / "curriculum"
"""Curriculum staging configs (default_curriculum.yaml)."""

# ---------------------------------------------------------------------------
# Data paths
# ---------------------------------------------------------------------------

DATA_DIR = Path(os.environ.get("MAGI_DATA_DIR", _REPO_ROOT / "data"))
"""Root data directory."""

TAXONOMY_DIR = DATA_DIR / "taxonomy"
"""Taxonomy artifacts: uni_router.json, node_hvs.pt, attn_tensors.json, etc."""

CONLLU_DIR = DATA_DIR / "conllu"
"""CoNLL-U treebank files (UD English-EWT)."""

# ---------------------------------------------------------------------------
# Build artifacts
# ---------------------------------------------------------------------------

BUILD_DIR = _REPO_ROOT / "build"
"""Compiled build artifacts from schema_compiler."""

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------

OUTPUT_DIR = Path(os.environ.get("MAGI_OUTPUT_DIR", _REPO_ROOT / "output"))
"""Root output directory."""

CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
"""Model checkpoints (HF format, per-step)."""

JOURNAL_DIR = OUTPUT_DIR / "journal"
"""Structured JSONL journal output."""

LOG_DIR = OUTPUT_DIR / "logs"
"""Training and inference logs."""

# ---------------------------------------------------------------------------
# Legacy (read-only reference, never imported at runtime)
# ---------------------------------------------------------------------------

LEGACY_DIR = _REPO_ROOT / "legacy"
"""Archived predecessor code — read-only reference."""

ORIGIN_DIR = _REPO_ROOT / "origin"
"""Original reference resources (DeepSeek exports, transformers template)."""

# ---------------------------------------------------------------------------
# Docs
# ---------------------------------------------------------------------------

DOCS_DIR = _REPO_ROOT / "docs"
"""Documentation root."""

EXAMPLES_DIR = DOCS_DIR / "examples"
"""Standalone tutorial and example documents."""

# ---------------------------------------------------------------------------
# Ensure output directories exist
# ---------------------------------------------------------------------------


def _ensure_dirs() -> None:
    """Create output directories if they don't exist (idempotent)."""
    for _d in [OUTPUT_DIR, CHECKPOINT_DIR, JOURNAL_DIR, LOG_DIR, BUILD_DIR, DATA_DIR, TAXONOMY_DIR]:
        _d.mkdir(parents=True, exist_ok=True)


_ensure_dirs()

# ---------------------------------------------------------------------------
# Convenience resolvers
# ---------------------------------------------------------------------------


def get_preset_path(name: str) -> Path:
    """Return the path to a model preset YAML file.

    Args:
        name: Preset name without extension (e.g. "tiny", "small", "base").

    Returns:
        Path to configs/presets/{name}.yaml
    """
    return PRESETS_DIR / f"{name}.yaml"


def get_taxonomy_path(name: str = "uni_router") -> Path:
    """Return the path to a taxonomy JSON file.

    Args:
        name: Taxonomy name without extension (default: "uni_router").

    Returns:
        Path to data/taxonomy/{name}.json
    """
    return TAXONOMY_DIR / f"{name}.json"


def get_build_artifact(name: str) -> Path:
    """Return the path to a build artifact.

    Args:
        name: Artifact filename (e.g. "node_hvs.pt", "gate_index.json").

    Returns:
        Path to build/{name}
    """
    return BUILD_DIR / name


# ---------------------------------------------------------------------------
# Re-export configuration classes when they exist
# ---------------------------------------------------------------------------

try:
    from magi.config.configuration import HumGPTConfig  # noqa: F401
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__ = [
    # Paths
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
    # Resolvers
    "get_preset_path",
    "get_taxonomy_path",
    "get_build_artifact",
]
