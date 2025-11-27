"""Configuration dataclasses for diffusion training and inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence


@dataclass(slots=True)
class DatasetConfig:
    """Describes how preprocessed trajectories are stored on disk."""

    root: Path
    """Directory containing ``*.npz`` trajectory chunks."""

    history: int = 12
    """Number of past frames (inclusive of the current frame)."""

    horizon: int = 16
    """Number of future frames to predict."""

    bodies: Sequence[str] = field(default_factory=list)
    """Optional subset of body names to keep in the dataset."""


@dataclass(slots=True)
class VAEConfig:
    """Hyper-parameters for the latent auto-encoder."""

    obs_dim: int
    proprio_dim: int
    action_dim: int
    latent_dim: int = 96
    hidden_dims: Sequence[int] = field(default_factory=lambda: (2048, 1024, 512))
    beta: float = 0.01
    lr: float = 1e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0


@dataclass(slots=True)
class DiffusionConfig:
    """Hyper-parameters for the latent state-action diffusion model."""

    state_dim: int
    latent_dim: int
    history: int
    horizon: int
    timesteps: int = 20
    noise_schedule: str = "cosine"
    hidden_dim: int = 512
    num_layers: int = 8
    num_heads: int = 4
    dropout: float = 0.1
    guidance_scale: float = 1.5
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0


@dataclass(slots=True)
class InferenceConfig:
    """Runtime parameters for guided sampling."""

    device: str = "cuda"
    use_amp: bool = True
    max_batch_size: int = 4
    ema_decay: float = 0.999
    guidance_scale: float = 1.5
