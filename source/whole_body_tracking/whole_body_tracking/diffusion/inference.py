"""High-level runner that combines the motion VAE and diffusion model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from .config import DiffusionConfig, InferenceConfig, VAEConfig
from .diffusion_model import NoiseScheduler, StateActionDiffusionModel
from .guidance import GuidanceFn
from .vae import MotionVAE


@dataclass(slots=True)
class DiffusionRuntime:
    vae: MotionVAE
    diffusion: StateActionDiffusionModel
    scheduler: NoiseScheduler
    diff_cfg: DiffusionConfig
    cfg: InferenceConfig

    @classmethod
    def from_checkpoints(
        cls,
        vae_path: Path,
        diffusion_path: Path,
        infer_cfg: InferenceConfig,
        device: str = "cuda",
    ) -> "DiffusionRuntime":
        device_obj = torch.device(device)
        vae_payload = torch.load(vae_path, map_location=device_obj)
        diff_payload = torch.load(diffusion_path, map_location=device_obj)

        vae_cfg = VAEConfig(**vae_payload["config"])
        vae = MotionVAE(
            ref_dim=vae_cfg.obs_dim,
            proprio_dim=vae_cfg.proprio_dim,
            action_dim=vae_cfg.action_dim,
            latent_dim=vae_cfg.latent_dim,
            hidden_dims=vae_cfg.hidden_dims,
        )
        vae.load_state_dict(vae_payload["state_dict"])
        vae.to(device_obj).eval()

        diff_cfg = DiffusionConfig(**diff_payload["config"])
        diffusion = StateActionDiffusionModel(
            state_dim=diff_cfg.state_dim,
            latent_dim=diff_cfg.latent_dim,
            hidden_dim=diff_cfg.hidden_dim,
            num_layers=diff_cfg.num_layers,
            num_heads=diff_cfg.num_heads,
            dropout=diff_cfg.dropout,
            history=diff_cfg.history,
            horizon=diff_cfg.horizon,
        )
        state_dict = diff_payload["state_dict"]
        if "ema_state_dict" in diff_payload:
            state_dict = diff_payload["ema_state_dict"]
        diffusion.load_state_dict(state_dict)
        diffusion.to(device_obj).eval()

        scheduler = NoiseScheduler(num_steps=diff_cfg.timesteps, schedule=diff_cfg.noise_schedule).to(device_obj)
        return cls(vae=vae, diffusion=diffusion, scheduler=scheduler, diff_cfg=diff_cfg, cfg=infer_cfg)

    @torch.no_grad()
    def step(
        self,
        history_states: torch.Tensor,
        history_latents: torch.Tensor,
        guidance_fn: GuidanceFn | None = None,
        proprio: torch.Tensor | None = None,
    ) -> torch.Tensor:
        device = next(self.diffusion.parameters()).device
        history = self.diff_cfg.history
        horizon = self.diff_cfg.horizon
        state_dim = self.diff_cfg.state_dim
        latent_dim = self.diff_cfg.latent_dim

        if history_states.shape[0] != history or history_latents.shape[0] != history:
            raise ValueError(f"Expected history length {history}, got {history_states.shape[0]}")
        if horizon < 1:
            raise ValueError("Diffusion horizon must be at least 1 step for inference")

        window = torch.zeros(1, history + horizon, state_dim + latent_dim, device=device)
        window[0, :history, :state_dim] = history_states.to(device)
        window[0, :history, state_dim:] = history_latents.to(device)

        traj = self.diffusion.sample(window, self.scheduler, guidance_fn, guidance_scale=self.cfg.guidance_scale)
        current_latent = traj[:, history, state_dim:]
        if proprio is None:
            raise ValueError("Proprioceptive input is required for decoding actions")
        proprio = proprio.to(device)
        return self.vae.decode(current_latent, proprio)
