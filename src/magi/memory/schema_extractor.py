"""
SchemaExtractor — VAE-based schema extraction from NREM replay batches.

Placeholder for formal VAE implementation (Phase X, C7).
Currently implements a simple prototype-based schema representation.

Spec: docs/abstract.md (VAE during NREM), docs/curriculum.md
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class SchemaExtractor(nn.Module):
    """VAE-based schema extraction from replay batches.

    Placeholder — full VAE implementation deferred to Phase X (C7).
    Currently provides prototype extraction via k-means-like clustering.
    """

    def __init__(self, hidden_dim: int = 256, latent_dim: int = 64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # Minimal VAE (placeholder — will be expanded in Phase X)
        self.encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim * 2),  # mu + logvar
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode hidden states to latent distribution."""
        h = self.encoder(x)
        mu, logvar = h.chunk(2, dim=-1)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass: encode → sample → decode.

        Returns:
            reconstructed: [B, H] decoded output.
            mu: [B, L] latent mean.
            logvar: [B, L] latent log variance.
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstructed = self.decode(z)
        return reconstructed, mu, logvar

    def vae_loss(
        self,
        reconstructed: torch.Tensor,
        original: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        beta: float = 1.0,
    ) -> torch.Tensor:
        """Beta-VAE loss: reconstruction + KL divergence."""
        recon_loss = nn.functional.mse_loss(reconstructed, original)
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + beta * kl_loss

    def extract_schema(self, batch_states: torch.Tensor) -> torch.Tensor:
        """Extract a schema prototype from a batch of hidden states."""
        mu, _ = self.encode(batch_states)
        return mu.mean(dim=0)  # [L] schema prototype
