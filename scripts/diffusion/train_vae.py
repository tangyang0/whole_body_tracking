#!/usr/bin/env python3
"""Train the conditional motion VAE used by the diffusion policy."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "source"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from whole_body_tracking.diffusion.config import VAEConfig
from whole_body_tracking.diffusion.data import VAEDataset, iter_npz_files, split_dataset
from whole_body_tracking.diffusion.trainers import TrainStats, VAETrainer
from whole_body_tracking.diffusion.vae import MotionVAE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True, help="Directory containing base dataset npz files")
    parser.add_argument("--output", type=Path, required=True, help="Checkpoint path (will be created)")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device to use")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Fraction of files for validation")
    parser.add_argument("--latent-dim", type=int, default=96)
    parser.add_argument("--hidden-dims", type=int, nargs="*", default=[2048, 1024, 512])
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    return parser.parse_args()


def collate_batch(batch):
    ref_obs, proprio, last_action, action = zip(*batch)
    ref_obs = torch.stack(ref_obs)
    proprio = torch.stack(proprio)
    last_action = torch.stack(last_action)
    action = torch.stack(action)
    ref_with_history = torch.cat([ref_obs, last_action], dim=-1)
    return ref_with_history, proprio, action


def save_checkpoint(path: Path, model: MotionVAE, cfg: VAEConfig, history: list[TrainStats]) -> None:
    payload = {
        "state_dict": model.state_dict(),
        "config": asdict(cfg),
        "history": [asdict(stats) for stats in history],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(payload["config"], f, indent=2)


def main() -> None:
    args = parse_args()
    files = list(iter_npz_files(args.dataset_root))
    if not files:
        raise FileNotFoundError(f"No dataset files found under {args.dataset_root}")
    train_files, val_files = split_dataset(files, val_ratio=args.val_ratio)
    train_ds = VAEDataset(train_files)
    val_ds = VAEDataset(val_files)

    sample = train_ds[0]
    ref_dim = sample[0].shape[-1] + sample[2].shape[-1]
    proprio_dim = sample[1].shape[-1]
    action_dim = sample[3].shape[-1]

    model = MotionVAE(
        ref_dim=ref_dim,
        proprio_dim=proprio_dim,
        action_dim=action_dim,
        latent_dim=args.latent_dim,
        hidden_dims=tuple(args.hidden_dims),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    device = torch.device(args.device)
    trainer = VAETrainer(model, optimizer, device, beta=args.beta, grad_clip=args.grad_clip)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_batch)

    history = trainer.fit(train_loader, val_loader, epochs=args.epochs)
    cfg = VAEConfig(
        obs_dim=ref_dim,
        proprio_dim=proprio_dim,
        action_dim=action_dim,
        latent_dim=args.latent_dim,
        hidden_dims=tuple(args.hidden_dims),
        beta=args.beta,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
    )
    save_checkpoint(args.output, model, cfg, history)
    print(f"[vae] saved checkpoint to {args.output}")


if __name__ == "__main__":
    main()
