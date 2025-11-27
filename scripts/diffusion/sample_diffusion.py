#!/usr/bin/env python3
"""Run a single guided diffusion step using trained checkpoints."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "source"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from whole_body_tracking.diffusion.guidance import GuidanceFn, joystick_velocity_cost
from whole_body_tracking.diffusion.inference import DiffusionRuntime
from whole_body_tracking.diffusion.config import InferenceConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vae-checkpoint", type=Path, required=True)
    parser.add_argument("--diffusion-checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-file", type=Path, required=True, help="Base dataset npz used for context")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--history", type=int, default=None, help="Override history length (otherwise inferred)")
    parser.add_argument("--target-vel", type=float, nargs=2, default=None, metavar=("VX", "VY"))
    return parser.parse_args()


def build_guidance(target_vel: tuple[float, float] | None) -> GuidanceFn | None:
    if target_vel is None:
        return None
    vx, vy = target_vel
    vel_tensor = torch.tensor([vx, vy], dtype=torch.float32)
    return joystick_velocity_cost(vel_tensor)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    infer_cfg = InferenceConfig(device=args.device)
    runtime = DiffusionRuntime.from_checkpoints(
        args.vae_checkpoint,
        args.diffusion_checkpoint,
        infer_cfg,
        device=args.device,
    )

    data = np.load(args.dataset_file)
    history = args.history or runtime.diff_cfg.history
    states = torch.from_numpy(data["states"][-history:]).float()
    ref_obs = data["ref_obs"].astype(np.float32)
    last_action = data["last_action"].astype(np.float32)
    proprio = torch.from_numpy(data["proprio"][-1]).float().unsqueeze(0)
    combined = np.concatenate([ref_obs, last_action], axis=-1)
    vae_input = torch.from_numpy(combined[-history:]).float()

    runtime.vae.eval()
    mean, _ = runtime.vae.encode(vae_input.to(device))
    history_latents = mean.detach().cpu()

    guidance = build_guidance(tuple(args.target_vel) if args.target_vel else None)
    action = runtime.step(states, history_latents, guidance_fn=guidance, proprio=proprio)
    print("[sample] action:", action.squeeze(0).cpu().numpy())


if __name__ == "__main__":
    main()
