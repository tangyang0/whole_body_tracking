#!/usr/bin/env python3
"""Encode reference trajectories with the trained VAE to obtain latent sequences."""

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

from whole_body_tracking.diffusion.config import VAEConfig
from whole_body_tracking.diffusion.vae import MotionVAE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True, help="Directory with base dataset npz files")
    parser.add_argument("--vae-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def load_vae(path: Path, device: torch.device) -> tuple[MotionVAE, VAEConfig]:
    payload = torch.load(path, map_location=device)
    cfg = VAEConfig(**payload["config"])
    model = MotionVAE(
        ref_dim=cfg.obs_dim,
        proprio_dim=cfg.proprio_dim,
        action_dim=cfg.action_dim,
        latent_dim=cfg.latent_dim,
        hidden_dims=cfg.hidden_dims,
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model, cfg


def encode_file(
    file_path: Path,
    vae: MotionVAE,
    device: torch.device,
    batch_size: int,
    output_path: Path,
) -> None:
    data = np.load(file_path)
    ref_obs = data["ref_obs"].astype(np.float32)
    last_action = data["last_action"].astype(np.float32)
    states = data["states"].astype(np.float32)
    actions = data["action"].astype(np.float32) if "action" in data else None

    combined = np.concatenate([ref_obs, last_action], axis=-1)
    latents = []
    for start in range(0, combined.shape[0], batch_size):
        end = min(start + batch_size, combined.shape[0])
        batch = torch.from_numpy(combined[start:end]).to(device)
        mean, _ = vae.encode(batch)
        latents.append(mean.detach().cpu().numpy())
    latents_arr = np.concatenate(latents, axis=0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = {
        "states": states,
        "latents": latents_arr.astype(np.float32),
    }
    if actions is not None:
        save_kwargs["actions"] = actions
    np.savez(output_path, **save_kwargs)
    print(f"[latents] {file_path.name} -> {output_path}")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    vae, _ = load_vae(args.vae_checkpoint, device)
    files = sorted(args.dataset_root.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No dataset files found under {args.dataset_root}")
    for file_path in files:
        encode_file(file_path, vae, device, args.batch_size, args.output_root / file_path.name)


if __name__ == "__main__":
    main()
