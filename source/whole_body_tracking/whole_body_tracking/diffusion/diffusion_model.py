"""Latent state-action diffusion model with classifier guidance."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .guidance import GuidanceContext, GuidanceFn


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half_dim, device=timesteps.device) / half_dim)
        args = timesteps.float().unsqueeze(-1) * freqs
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class TransformerBackbone(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, num_layers: int, num_heads: int, dropout: float):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.net = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass(slots=True)
class DenoiseOutput:
    prediction: torch.Tensor
    guidance: torch.Tensor


class StateActionDiffusionModel(nn.Module):
    """Predicts clean trajectories from noisy inputs."""

    def __init__(
        self,
        state_dim: int,
        latent_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
        history: int,
        horizon: int,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.latent_dim = latent_dim
        self.history = history
        self.horizon = horizon
        self.timesteps = SinusoidalEmbedding(hidden_dim)

        self.state_proj = nn.Linear(state_dim, hidden_dim)
        self.latent_proj = nn.Linear(latent_dim, hidden_dim)
        self.backbone = TransformerBackbone(hidden_dim, hidden_dim * 4, num_layers, num_heads, dropout)
        self.output = nn.Linear(hidden_dim, state_dim + latent_dim)

    def forward(self, noisy: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        emb = self.timesteps(t).unsqueeze(1)
        state_latent = self.state_proj(noisy[..., : self.state_dim]) + self.latent_proj(noisy[..., self.state_dim :])
        h = state_latent + emb
        h = self.backbone(h)
        delta = self.output(h)
        return noisy + delta

    def sample(
        self,
        batch: torch.Tensor,
        scheduler: "NoiseScheduler",
        guidance_fn: GuidanceFn | None = None,
        guidance_scale: float = 1.5,
    ) -> torch.Tensor:
        device = batch.device
        prefix = batch[:, : self.history].clone()
        noisy = scheduler.init_noise(batch)
        noisy[:, : self.history] = prefix
        ctx_manager = torch.enable_grad() if guidance_fn is not None else torch.no_grad()
        with ctx_manager:
            for t in scheduler.timesteps():
                t_batch = torch.full((batch.size(0),), t, device=device, dtype=torch.long)
                noisy.requires_grad_(guidance_fn is not None)
                pred = self.forward(noisy, t_batch)
                if guidance_fn is not None:
                    ctx = GuidanceContext(traj=noisy, history=self.history, horizon=self.horizon)
                    cost = guidance_fn(ctx)
                    if cost.dim() != 0:
                        cost = cost.mean()
                    grad = torch.autograd.grad(cost, noisy, retain_graph=False)[0]
                    pred = pred - guidance_scale * grad
                noisy = scheduler.step(pred, noisy, t)
                noisy = noisy.detach()
                noisy[:, : self.history] = prefix
        return noisy


class NoiseScheduler:
    """Cosine or linear beta scheduler implementing DDPM updates."""

    def __init__(self, num_steps: int, schedule: str = "cosine"):
        self.num_steps = num_steps
        self.schedule = schedule
        self._precompute()

    def _precompute(self) -> None:
        if self.schedule == "cosine":
            timesteps = torch.arange(self.num_steps + 1, dtype=torch.float32)
            alphas_cumprod = torch.cos(((timesteps / self.num_steps) + 0.008) / 1.008 * math.pi / 2) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            alphas_cumprod = torch.clamp(alphas_cumprod, min=1e-5)
            alphas_cumprod = alphas_cumprod[:-1]
        else:
            betas = torch.linspace(1e-4, 0.02, self.num_steps)
            alphas = 1.0 - betas
            alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.alphas_cumprod = alphas_cumprod

    def to(self, device: torch.device) -> "NoiseScheduler":
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        return self

    def timesteps(self) -> list[int]:
        return list(range(self.num_steps - 1, -1, -1))

    def init_noise(self, reference: torch.Tensor) -> torch.Tensor:
        return torch.randn_like(reference)

    def add_training_noise(self, clean: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        device = clean.device
        alphas = self.alphas_cumprod.to(device)[t].view(-1, 1, 1)
        noise = torch.randn_like(clean)
        noisy = torch.sqrt(alphas) * clean + torch.sqrt(1 - alphas) * noise
        return noisy, noise

    def step(self, pred: torch.Tensor, noisy: torch.Tensor, t: int) -> torch.Tensor:
        device = noisy.device
        alphas = self.alphas_cumprod.to(device)
        alpha_t = alphas[t]
        alpha_prev = alphas[t - 1] if t > 0 else torch.tensor(1.0, device=device, dtype=alphas.dtype)
        beta_t = torch.clamp(1 - alpha_t / alpha_prev, min=1e-5)
        pred_noise = (noisy - torch.sqrt(alpha_t) * pred) / torch.sqrt(1 - alpha_t)
        mean = torch.sqrt(alpha_prev) * pred + torch.sqrt(1 - alpha_prev) * pred_noise
        if t > 0:
            noise = torch.randn_like(noisy)
            return mean + torch.sqrt(beta_t) * noise
        return mean
