"""Task-specific guidance costs and OU noise helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(slots=True)
class GuidanceContext:
    """Holds intermediate tensors for reusable gradient computation."""

    traj: torch.Tensor
    history: int
    horizon: int


GuidanceFn = Callable[[GuidanceContext], torch.Tensor]


def joystick_velocity_cost(target_vel: torch.Tensor) -> GuidanceFn:
    """Return a guidance function that penalizes planar velocity error."""

    target_vel = target_vel.clone().view(1, 2)

    def _cost(ctx: GuidanceContext) -> torch.Tensor:
        # assume state layout [..., vx, vy, ...] with planar velocity after history index
        vxvy = ctx.traj[:, ctx.history :, :2]
        err = vxvy - target_vel
        return 0.5 * (err**2).mean()

    return _cost


def waypoint_cost(target_pos: torch.Tensor) -> GuidanceFn:
    """Penalize distance to a planar waypoint while damping near goal."""

    target = target_pos.clone().view(1, 2)

    def _cost(ctx: GuidanceContext) -> torch.Tensor:
        # assume planar position stored after velocities (indices 2:4)
        pos = ctx.traj[:, ctx.history :, 2:4]
        dist = torch.linalg.norm(pos - target, dim=-1)
        weights = 1 - torch.exp(-2 * dist)
        positional = (weights * dist).mean()
        terminal_speed = torch.linalg.norm(ctx.traj[:, -1, :2], dim=-1).mean()
        return positional + 0.1 * terminal_speed

    return _cost


def sdf_obstacle_cost(obstacle_fn: Callable[[torch.Tensor], torch.Tensor], margin: float = 0.1) -> GuidanceFn:
    """Turn a differentiable SDF callable into a relaxed barrier cost."""

    def barrier(x: torch.Tensor) -> torch.Tensor:
        inside = x < margin
        safe = ~inside
        val = torch.zeros_like(x)
        val[safe] = -torch.log(torch.clamp(x[safe], min=1e-4))
        val[inside] = -torch.log(torch.clamp(margin, min=1e-4)) + 0.5 * ((x[inside] - 2 * margin) / margin) ** 2
        return val

    def _cost(ctx: GuidanceContext) -> torch.Tensor:
        pos = ctx.traj[:, ctx.history :, 2:5]  # xyz
        sdf = obstacle_fn(pos)
        return barrier(sdf).mean()

    return _cost


class OrnsteinUhlenbeckNoise:
    """Time-correlated noise process used during dataset collection."""

    def __init__(self, dim: int, theta: float = 0.8, sigma: float = 0.1, dt: float = 1.0, device: torch.device | str = "cpu"):
        self.theta = theta
        self.sigma = sigma
        self.dt = dt
        self.state = torch.zeros(dim, device=device)

    @torch.no_grad()
    def reset(self) -> None:
        self.state.zero_()

    @torch.no_grad()
    def sample(self) -> torch.Tensor:
        noise = torch.randn_like(self.state)
        dx = self.theta * (-self.state) * self.dt + self.sigma * (self.dt**0.5) * noise
        self.state = self.state + dx
        return self.state
