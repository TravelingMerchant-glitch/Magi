"""
LoadBalancer — Mixtral-style auxiliary loss for expert utilization.

Borrowed from: transformers.models.mixtral.modeling_mixtral.load_balancing_loss_func

Ensures uniform expert utilization during training. Added as an auxiliary loss term
to the main language modeling loss: total_loss = lm_loss + alpha * aux_loss.

Integration: magi.model.moe.load_balancer
Used by: HumGPTForCausalLM.forward() (Phase 3c integration)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class LoadBalancer(nn.Module):
    """Computes load balancing auxiliary loss for compartment MoE.

    Args:
        n_experts: Number of compartments (default 9).
        alpha: Auxiliary loss coefficient (scales contribution to total loss).
        router_z_loss_coef: Coefficient for router z-loss (prevents logit explosion).
    """

    def __init__(
        self,
        n_experts: int = 9,
        alpha: float = 0.01,
        router_z_loss_coef: float = 0.001,
    ):
        super().__init__()
        self.n_experts = n_experts
        self.alpha = alpha
        self.router_z_loss_coef = router_z_loss_coef

    def forward(
        self,
        router_logits: torch.Tensor,  # [B, T, C]
        attention_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Compute load balancing loss and router z-loss.

        Args:
            router_logits: Raw routing logits from MoERouter.
            attention_mask: [B, T] optional padding mask.

        Returns:
            Dict with "aux_loss" and "router_z_loss" tensors.
        """
        B, T, C = router_logits.shape

        if attention_mask is not None:
            # Mask out padding tokens
            mask = attention_mask.unsqueeze(-1).float()  # [B, T, 1]
        else:
            mask = torch.ones(B, T, 1, device=router_logits.device)

        # Router probabilities
        router_probs = router_logits.softmax(dim=-1)  # [B, T, C]

        # Fraction of tokens dispatched to each expert
        # (soft assignment — weighted by router probability)
        f_i = (router_probs * mask).sum(dim=(0, 1)) / mask.sum()  # [C]

        # Mean router probability per expert
        P_i = router_probs.mean(dim=(0, 1))  # [C]

        # Load balancing loss: N * sum(f_i * P_i)
        aux_loss = C * (f_i * P_i).sum()

        # Router z-loss: log(sum(exp(logits)))^2 — prevents logit explosion
        router_z_loss = torch.logsumexp(router_logits, dim=-1).square().mean()

        return {
            "aux_loss": aux_loss * self.alpha,
            "router_z_loss": router_z_loss * self.router_z_loss_coef,
        }
