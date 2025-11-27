"""Reusable training loops for the motion VAE and diffusion model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .diffusion_model import NoiseScheduler, StateActionDiffusionModel
from .vae import MotionVAE


@dataclass(slots=True)
class TrainStats:
    train_loss: float
    val_loss: float
    epoch: int


class AverageMeter:
    def __init__(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += float(value) * n
        self.count += n

    @property
    def average(self) -> float:
        return self.total / max(self.count, 1)


class ExponentialMovingAverage:
    def __init__(self, source: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in source.state_dict().items()}

    def update(self, source: nn.Module) -> None:
        for name, param in source.state_dict().items():
            self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=1 - self.decay)

    def copy_to(self, target: nn.Module) -> None:
        target.load_state_dict(self.shadow)


class VAETrainer:
    def __init__(
        self,
        model: MotionVAE,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        *,
        beta: float = 0.01,
        grad_clip: float = 1.0,
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.beta = beta
        self.grad_clip = grad_clip

    def _iterate(self, loader: DataLoader, train: bool) -> float:
        meter = AverageMeter()
        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            if train:
                self.model.train()
            else:
                self.model.eval()
            for ref_obs, proprio, target in loader:
                ref_obs = ref_obs.to(self.device)
                proprio = proprio.to(self.device)
                target = target.to(self.device)
                output = self.model(ref_obs, proprio)
                loss = MotionVAE.loss_fn(output.action, target, output.mean, output.logvar, beta=self.beta)
                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    if self.grad_clip is not None:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.optimizer.step()
                meter.update(loss.item(), ref_obs.size(0))
        return meter.average

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int) -> list[TrainStats]:
        history: list[TrainStats] = []
        for epoch in range(1, epochs + 1):
            train_loss = self._iterate(train_loader, train=True)
            val_loss = self._iterate(val_loader, train=False)
            history.append(TrainStats(train_loss=train_loss, val_loss=val_loss, epoch=epoch))
        return history


class DiffusionTrainer:
    def __init__(
        self,
        model: StateActionDiffusionModel,
        optimizer: torch.optim.Optimizer,
        scheduler: NoiseScheduler,
        device: torch.device,
        *,
        grad_clip: float = 1.0,
        ema_decay: float | None = None,
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.noise_scheduler = scheduler
        self.device = device
        self.grad_clip = grad_clip
        self.ema = ExponentialMovingAverage(self.model, ema_decay) if ema_decay else None

    def _iterate(self, loader: DataLoader, train: bool) -> float:
        meter = AverageMeter()
        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            self.model.train(mode=train)
            for states, latents in loader:
                clean = torch.cat([states, latents], dim=-1).to(self.device)
                t = torch.randint(0, self.noise_scheduler.num_steps, (clean.size(0),), device=self.device)
                noisy, _ = self.noise_scheduler.add_training_noise(clean, t)
                pred = self.model(noisy, t)
                loss = F.mse_loss(pred, clean)
                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    if self.grad_clip is not None:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.optimizer.step()
                    if self.ema is not None:
                        self.ema.update(self.model)
                meter.update(loss.item(), clean.size(0))
        return meter.average

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int) -> list[TrainStats]:
        history: list[TrainStats] = []
        for epoch in range(1, epochs + 1):
            train_loss = self._iterate(train_loader, train=True)
            val_loss = self._iterate(val_loader, train=False)
            history.append(TrainStats(train_loss=train_loss, val_loss=val_loss, epoch=epoch))
        return history