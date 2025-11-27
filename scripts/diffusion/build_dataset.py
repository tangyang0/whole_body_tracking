#!/usr/bin/env python3
"""Convert motion reference files into base datasets for VAE/diffusion training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "source"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from whole_body_tracking.diffusion.preprocess import build_base_dataset  # noqa: E402


def iter_motion_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    motion_files = sorted(root.rglob("*.npz"))
    if not motion_files:
        raise FileNotFoundError(f"No .npz motion files found under {root}")
    return motion_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-root", type=Path, required=True, help="Directory or file containing motion.npz files")
    parser.add_argument("--output-root", type=Path, required=True, help="Where to store processed datasets")
    parser.add_argument("--anchor-index", type=int, default=0, help="Body index used as anchor (default: 0)")
    parser.add_argument("--body-count", type=int, default=None, help="Optional number of bodies to keep")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N files (debug only)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    motion_files = iter_motion_files(args.motion_root)
    if args.limit is not None:
        motion_files = motion_files[: args.limit]
    args.output_root.mkdir(parents=True, exist_ok=True)
    for motion_path in motion_files:
        rel_name = motion_path.stem
        output_file = args.output_root / f"{rel_name}.npz"
        meta = build_base_dataset(motion_path, output_file, anchor_index=args.anchor_index, body_count=args.body_count)
        print(f"[dataset] {motion_path} -> {output_file} :: {meta}")


if __name__ == "__main__":
    main()
