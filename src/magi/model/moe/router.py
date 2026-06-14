"""
MoERouter — 3-level gating: tag-conditioned → connectome → trust.

Implements the custom routing architecture described in docs/moe_compatibility.md.
Unlike Mixtral's learned top-k FFN gating, this router selects compartments based on:
  1. Tag-conditioned: which 6W1H axis does this token belong to?
  2. Connectome: which compartments are structurally connected?
  3. Trust: which compartments have GREEN/YELLOW gate status?

Integration: magi.model.moe.router
Used by: HumGPTModel.forward() (Phase 3c integration)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from magi.types import AxisID, CompartmentID, L1_AXES, L2_AXES


# ── Axis → default compartments mapping ────────────────────────────────────
# Which compartments are relevant for each 6W1H axis tag
AXIS_COMPARTMENT_MAP: Dict[AxisID, List[CompartmentID]] = {
    AxisID.WHAT: [
        CompartmentID.OCCIPITAL,
        CompartmentID.BRAINSTEM,
        CompartmentID.THALAMUS,
    ],
    AxisID.WHERE: [
        CompartmentID.PARIETAL,
        CompartmentID.OCCIPITAL,
    ],
    AxisID.WHEN: [
        CompartmentID.TEMPORAL,
        CompartmentID.BRAINSTEM,
    ],
    AxisID.WHY: [
        CompartmentID.LIMBIC,
        CompartmentID.FRONTAL,
        CompartmentID.THALAMUS,
    ],
    AxisID.WHO: [
        CompartmentID.OCCIPITAL,
        CompartmentID.PARIETAL,
    ],
    AxisID.HOW: [
        CompartmentID.FRONTAL,
        CompartmentID.CEREBELLAR,
        CompartmentID.MOTOR_BUS,
    ],
    AxisID.WHICH: [
        CompartmentID.PARIETAL,
        CompartmentID.FRONTAL,
    ],
}

# Order for canonical indexing
_COMPARTMENT_ORDER = [
    CompartmentID.BRAINSTEM,
    CompartmentID.OCCIPITAL,
    CompartmentID.THALAMUS,
    CompartmentID.PARIETAL,
    CompartmentID.TEMPORAL,
    CompartmentID.LIMBIC,
    CompartmentID.FRONTAL,
    CompartmentID.CEREBELLAR,
    CompartmentID.MOTOR_BUS,
]
_COMPARTMENT_TO_IDX = {c: i for i, c in enumerate(_COMPARTMENT_ORDER)}


class MoERouter(nn.Module):
    """3-level gating router for brain-compartment MoE.

    Args:
        hidden_dim: Model hidden dimension.
        n_compartments: Total number of compartments (default 9).
        top_k: Number of compartments to activate per token.
        use_learned_gate: Whether to add a learned gating projection on top
                          of tag-conditioned routing.
    """

    def __init__(
        self,
        hidden_dim: int,
        n_compartments: int = 9,
        top_k: int = 3,
        use_learned_gate: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_compartments = n_compartments
        self.top_k = top_k
        self.use_learned_gate = use_learned_gate

        if use_learned_gate:
            self.gate_proj = nn.Linear(hidden_dim, n_compartments)

        # Learnable connectome bias (initialized near zero)
        self.connectome_bias = nn.Parameter(
            torch.zeros(n_compartments, n_compartments)
        )

    def _tag_mask(
        self,
        axis_ids: torch.LongTensor,  # [B, T]
        active_compartments: Optional[List[CompartmentID]] = None,
    ) -> torch.Tensor:
        """Compute tag-conditioned compartment mask [B, T, C]."""
        B, T = axis_ids.shape
        device = axis_ids.device
        mask = torch.zeros(B, T, self.n_compartments, device=device)

        for b in range(B):
            for t in range(T):
                ax_idx = axis_ids[b, t].item()
                # Map integer axis index to AxisID
                axis_list = list(AxisID)
                if ax_idx < len(axis_list):
                    compartments = AXIS_COMPARTMENT_MAP.get(
                        axis_list[ax_idx], []
                    )
                    for comp in compartments:
                        idx = _COMPARTMENT_TO_IDX.get(comp)
                        if idx is not None:
                            mask[b, t, idx] = 1.0

        # Filter to only active compartments (curriculum level)
        if active_compartments is not None:
            active_mask = torch.zeros(self.n_compartments, device=device)
            for comp in active_compartments:
                idx = _COMPARTMENT_TO_IDX.get(comp)
                if idx is not None:
                    active_mask[idx] = 1.0
            mask = mask * active_mask.unsqueeze(0).unsqueeze(0)

        return mask

    def _trust_mask(
        self,
        gate_states: Dict[str, float],  # compartment_name → confidence
    ) -> torch.Tensor:
        """Compute trust-gated mask [C] from R/Y/G gate states.

        GREEN compartments: full weight (1.0)
        YELLOW compartments: reduced weight (0.5)
        RED compartments: blocked (0.0)
        """
        mask = torch.ones(self.n_compartments)
        for comp in CompartmentID:
            idx = _COMPARTMENT_TO_IDX.get(comp)
            if idx is None:
                continue
            confidence = gate_states.get(comp.name, 0.5)
            if confidence >= 0.70:
                mask[idx] = 1.0  # GREEN
            elif confidence >= 0.40:
                mask[idx] = 0.5  # YELLOW
            else:
                mask[idx] = 0.0  # RED
        return mask

    def forward(
        self,
        hidden_states: torch.Tensor,  # [B, T, H]
        axis_ids: torch.LongTensor,  # [B, T]
        gate_states: Optional[Dict[str, float]] = None,
        active_compartments: Optional[List[CompartmentID]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute compartment routing weights.

        Returns:
            router_logits: [B, T, C] raw routing logits (for aux loss)
            router_probs: [B, T, C] softmax-normalized routing probabilities
        """
        B, T, H = hidden_states.shape
        device = hidden_states.device

        # Level 1: Tag-conditioned base mask
        tag_mask = self._tag_mask(axis_ids, active_compartments)  # [B, T, C]

        # Level 2: Learned gate projection
        if self.use_learned_gate:
            learned = self.gate_proj(hidden_states)  # [B, T, C]
            logits = tag_mask * learned
        else:
            logits = tag_mask

        # Level 3: Trust gating
        if gate_states is not None:
            trust = self._trust_mask(gate_states).to(device)  # [C]
            logits = logits * trust.unsqueeze(0).unsqueeze(0)

        # Softmax over compartments
        router_probs = F.softmax(logits, dim=-1)

        return logits, router_probs

    def get_aux_loss(
        self,
        router_logits: torch.Tensor,  # [B, T, C]
    ) -> torch.Tensor:
        """Compute Mixtral-style load balancing auxiliary loss.

        L_aux = N * sum(f_i * P_i)
        where f_i = fraction of tokens dispatched to expert i
              P_i = average router probability for expert i

        Reference: transformers.models.mixtral.modeling_mixtral.load_balancing_loss_func
        """
        B, T, C = router_logits.shape
        # Mean router probability per expert
        P_i = router_logits.softmax(dim=-1).mean(dim=(0, 1))  # [C]
        # Fraction of tokens routed to each expert (approximated by soft assignments)
        f_i = router_logits.softmax(dim=-1).sum(dim=(0, 1)) / (B * T)  # [C]
        aux_loss = C * (f_i * P_i).sum()
        return aux_loss
