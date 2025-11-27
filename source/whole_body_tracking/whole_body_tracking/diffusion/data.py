"""Utilities for building state/latent datasets used by the diffusion pipeline."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(slots=True)
class TrajectoryWindow:
    """Container holding a single trajectory window.

    Attributes:
        states: (T, state_dim) tensor of root/body features expressed in the
            character-yaw frame.
        latents: (T, latent_dim) tensor produced by the motion VAE encoder.
        actions: Optional (T, action_dim) tensor of decoder targets.
    """

    states: torch.Tensor
    latents: torch.Tensor
    actions: torch.Tensor | None = None

    def to(self, device: torch.device) -> "TrajectoryWindow":
        return TrajectoryWindow(
            states=self.states.to(device),
            latents=self.latents.to(device),
            actions=None if self.actions is None else self.actions.to(device),
        )


def _load_npz_file(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path)
    return {k: data[k] for k in data.files}


class VAEDataset(Dataset):
    """Dataset of reference-conditioned observations and joint actions."""

    def __init__(self, files: Sequence[Path]):
        super().__init__()
        self._files = list(files)
        if not self._files:
            raise ValueError("VAEDataset received an empty file list")
        self._index = []
        for file_idx, path in enumerate(self._files):
            data = _load_npz_file(path)
            length = data["ref_obs"].shape[0]
            self._index.extend((file_idx, i) for i in range(length))
        self._cache: dict[int, dict[str, np.ndarray]] = {}

    def __len__(self) -> int:  # noqa: D401
        return len(self._index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        file_idx, frame_idx = self._index[idx]
        if file_idx not in self._cache:
            self._cache[file_idx] = _load_npz_file(self._files[file_idx])
        buf = self._cache[file_idx]
        ref_obs = torch.from_numpy(buf["ref_obs"][frame_idx]).float()
        proprio = torch.from_numpy(buf["proprio"][frame_idx]).float()
        last_action = torch.from_numpy(buf["last_action"][frame_idx]).float()
        action = torch.from_numpy(buf["action"][frame_idx]).float()
        return ref_obs, proprio, last_action, action


class DiffusionDataset(Dataset):
    """Dataset returning trajectory windows of states/latents/actions."""

    def __init__(
        self,
        files: Iterable[Path],
        window: int,
    ) -> None:
        super().__init__()
        self._files = list(files)
        if not self._files:
            raise ValueError("DiffusionDataset received an empty file list")
        self._window = window
        self._index: list[tuple[int, int]] = []
        for file_idx, path in enumerate(self._files):
            data = _load_npz_file(path)
            length = data["states"].shape[0]
            for start in range(0, length - window + 1):
                self._index.append((file_idx, start))
        self._cache: dict[int, dict[str, np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> TrajectoryWindow:
        file_idx, start = self._index[idx]
        if file_idx not in self._cache:
            self._cache[file_idx] = _load_npz_file(self._files[file_idx])
        buf = self._cache[file_idx]
        end = start + self._window
        states = torch.from_numpy(buf["states"][start:end]).float()
        latents = torch.from_numpy(buf["latents"][start:end]).float()
        actions = (
            torch.from_numpy(buf["actions"][start:end]).float()
            if "actions" in buf
            else None
        )
        return TrajectoryWindow(states=states, latents=latents, actions=actions)


def split_dataset(files: Sequence[Path], val_ratio: float = 0.05) -> tuple[list[Path], list[Path]]:
    """Randomly split files into train and validation subsets."""

    files = list(files)
    rng = random.Random(0)
    rng.shuffle(files)
    cut = max(1, int(len(files) * (1 - val_ratio)))
    return files[:cut], files[cut:]


def iter_npz_files(root: Path, suffix: str = ".npz") -> Iterator[Path]:
    """Yield all files matching ``suffix`` within ``root`` recursively."""

    for path in sorted(root.rglob(f"*{suffix}")):
        if path.is_file():
            yield path
