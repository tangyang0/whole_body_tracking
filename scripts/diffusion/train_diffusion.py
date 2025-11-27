#!/usr/bin/env python3
"""Train the latent state-action diffusion transformer."""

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

from whole_body_tracking.diffusion.config import DiffusionConfig
from whole_body_tracking.diffusion.data import DiffusionDataset, iter_npz_files, split_dataset
from whole_body_tracking.diffusion.diffusion_model import NoiseScheduler, StateActionDiffusionModel
from whole_body_tracking.diffusion.trainers import DiffusionTrainer, TrainStats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--history", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--timesteps", type=int, default=20)
    parser.add_argument("--noise-schedule", type=str, default="cosine", choices=["cosine", "linear"])
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    return parser.parse_args()


def collate_windows(batch):
    states = torch.stack([item.states for item in batch], dim=0)
    latents = torch.stack([item.latents for item in batch], dim=0)
    return states, latents


def save_checkpoint(
    path: Path,
    model: StateActionDiffusionModel,
    cfg: DiffusionConfig,
    history: list[TrainStats],
    ema_state: dict[str, torch.Tensor] | None,
) -> None:
    payload = {
        "state_dict": model.state_dict(),
        "config": asdict(cfg),
        "history": [asdict(stats) for stats in history],
    }
    if ema_state is not None:
        payload["ema_state_dict"] = {k: v.cpu() for k, v in ema_state.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)


def main() -> None:
    args = parse_args()
    files = list(iter_npz_files(args.dataset_root))
    if not files:
        raise FileNotFoundError(f"No latent dataset files found under {args.dataset_root}")
    train_files, val_files = split_dataset(files, val_ratio=args.val_ratio)

    window = args.history + args.horizon
    train_ds = DiffusionDataset(train_files, window=window)
    val_ds = DiffusionDataset(val_files, window=window)

    sample = train_ds[0]
    state_dim = sample.states.shape[-1]
    latent_dim = sample.latents.shape[-1]

    model = StateActionDiffusionModel(
        state_dim=state_dim,
        latent_dim=latent_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        history=args.history,
        horizon=args.horizon,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    device = torch.device(args.device)
    scheduler = NoiseScheduler(num_steps=args.timesteps, schedule=args.noise_schedule).to(device)
    trainer = DiffusionTrainer(model, optimizer, scheduler, device, grad_clip=args.grad_clip, ema_decay=args.ema_decay)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_windows,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_windows,
        drop_last=False,
    )

    history = trainer.fit(train_loader, val_loader, epochs=args.epochs)
    cfg = DiffusionConfig(
        state_dim=state_dim,
        latent_dim=latent_dim,
        history=args.history,
        horizon=args.horizon,
        timesteps=args.timesteps,
        noise_schedule=args.noise_schedule,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        guidance_scale=1.5,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
    )
    ema_state = trainer.ema.shadow if trainer.ema is not None else None
    save_checkpoint(args.output, model, cfg, history, ema_state)
    print(f"[diffusion] saved checkpoint to {args.output}")


if __name__ == "__main__":
    main()
