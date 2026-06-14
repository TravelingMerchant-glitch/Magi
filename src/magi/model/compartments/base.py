"""
BaseCompartment — Abstract base class for all brain compartment experts.

Each compartment is a full sub-network with a distinct internal architecture.
They are NOT interchangeable FFNs (unlike Mixtral experts). The ABC enforces:
  - compartment_id: which CompartmentID this expert embodies
  - primary_axis: which 6W1H axis this compartment primarily serves
  - curriculum_level: developmental level when this compartment unlocks

Spec reference: docs/examples/brain_compartments.md, docs/blueprint.md
Implementation reference: src/magi/variants/brain_moe.py
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from magi.types import CompartmentID, AxisID


@dataclass
class CompartmentOutput:
    """Standardized output from any compartment's forward pass."""

    hidden_states: torch.Tensor  # [B, T, H] or [B, H]
    trust_signature: Optional[Dict[str, float]] = None  # per-axis trust weights
    coaching_signals: Optional[list] = None
    metadata: Dict[str, Any] = None  # compartment-specific extras

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class BaseCompartment(nn.Module, ABC):
    """Abstract base for all 8 brain compartment experts.

    Subclasses must define:
      - compartment_id (class attribute): CompartmentID enum value
      - primary_axis (class attribute): AxisID enum value
      - curriculum_level (class attribute): int 0-5
      - forward(): process input through the compartment's specialized sub-network
      - get_connectome_weights(): return [C] weights for cross-compartment attention
    """

    # ── Class attributes (override in subclasses) ──────────────────────────
    compartment_id: CompartmentID
    primary_axis: AxisID
    curriculum_level: int

    def __init__(self, hidden_dim: int, **kwargs):
        super().__init__()
        self.hidden_dim = hidden_dim

    @abstractmethod
    def forward(self, hidden_states: torch.Tensor, **kwargs) -> CompartmentOutput:
        """Process input through this compartment's specialized sub-network.

        Args:
            hidden_states: [B, T, H] input tensor.
            **kwargs: Compartment-specific arguments.

        Returns:
            CompartmentOutput with hidden_states, trust_signature, coaching_signals.
        """
        ...

    def get_connectome_weights(self) -> torch.Tensor:
        """Return [n_all_compartments] weight vector for cross-compartment attention.

        Default: uniform weights. Override for compartments with specific connectivity
        patterns (e.g., FrontalRouter uses SC/FC matrices).
        """
        return torch.ones(9) / 9  # uniform prior

    @property
    def name(self) -> str:
        return self.compartment_id.name

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"axis={self.primary_axis.value}, "
            f"level=L{self.curriculum_level})"
        )
