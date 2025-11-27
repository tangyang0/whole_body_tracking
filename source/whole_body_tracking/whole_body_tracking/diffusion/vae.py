"""Variational auto-encoder that maps reference observations to latent actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(slots=True)
class VAEOutput:
    action: torch.Tensor
    mean: torch.Tensor
    logvar: torch.Tensor


class MotionVAE(nn.Module):
    """Conditional VAE that splits reference and proprioceptive inputs."""

    def __init__(
        self,
        ref_dim: int,
        proprio_dim: int,
        action_dim: int,
        latent_dim: int = 96,
        hidden_dims: Sequence[int] = (2048, 1024, 512),
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        enc_layers: list[nn.Module] = []
        last = ref_dim
        for width in hidden_dims:
            enc_layers += [nn.Linear(last, width), nn.ELU()]
            last = width
        self.encoder = nn.Sequential(*enc_layers)
        self.mean = nn.Linear(last, latent_dim)
        self.logvar = nn.Linear(last, latent_dim)

        dec_layers: list[nn.Module] = []
        dec_in = latent_dim + proprio_dim
        for width in reversed(hidden_dims):
            dec_layers += [nn.Linear(dec_in, width), nn.ELU()]
            dec_in = width
        dec_layers.append(nn.Linear(dec_in, action_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, ref_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(ref_obs)
        return self.mean(h), self.logvar(h)

    def decode(self, z: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([z, proprio], dim=-1)
        return self.decoder(inp)

    def reparameterize(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std

    def forward(
        self,
        ref_obs: torch.Tensor,
        proprio: torch.Tensor,
    ) -> VAEOutput:
        mean, logvar = self.encode(ref_obs)
        latent = self.reparameterize(mean, logvar)
        action = self.decode(latent, proprio)
        return VAEOutput(action=action, mean=mean, logvar=logvar)

    @staticmethod
    def loss_fn(
        prediction: torch.Tensor,
        target: torch.Tensor,
        mean: torch.Tensor,
        logvar: torch.Tensor,
        beta: float = 0.01,
    ) -> torch.Tensor:
        recon = F.mse_loss(prediction, target)
        kl = -0.5 * torch.mean(1 + logvar - mean.pow(2) - logvar.exp())
        return recon + beta * kl
