"""Utilities to convert reference motions into diffusion-ready datasets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(slots=True)
class MotionClip:
    fps: float
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    body_pos_w: np.ndarray
    body_quat_w: np.ndarray
    body_lin_vel_w: np.ndarray
    body_ang_vel_w: np.ndarray

    @property
    def num_frames(self) -> int:
        return self.joint_pos.shape[0]

    @property
    def num_bodies(self) -> int:
        return self.body_pos_w.shape[1]


def load_motion_clip(path: Path) -> MotionClip:
    data = np.load(path)
    return MotionClip(
        fps=float(data["fps"][0] if data["fps"].ndim > 0 else data["fps"]),
        joint_pos=data["joint_pos"].astype(np.float32),
        joint_vel=data["joint_vel"].astype(np.float32),
        body_pos_w=data["body_pos_w"].astype(np.float32),
        body_quat_w=data["body_quat_w"].astype(np.float32),
        body_lin_vel_w=data["body_lin_vel_w"].astype(np.float32),
        body_ang_vel_w=data["body_ang_vel_w"].astype(np.float32),
    )


def _quat_normalize(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q, axis=-1, keepdims=True) + 1e-8
    return q / norm


def _quat_conjugate(q: np.ndarray) -> np.ndarray:
    conj = q.copy()
    conj[..., 1:] *= -1
    return conj


def _quat_mul(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Quaternion multiplication in wxyz convention."""

    w0, x0, y0, z0 = np.split(q, 4, axis=-1)
    w1, x1, y1, z1 = np.split(r, 4, axis=-1)
    w = w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1
    x = w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1
    y = w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1
    z = w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1
    return np.concatenate([w, x, y, z], axis=-1)


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector(s) v by quaternion(s) q (wxyz)."""

    # optimized version of q * (0, v) * conj(q)
    u = q[..., 1:]
    s = q[..., :1]
    cross = np.cross(u, v)
    return v + 2 * (s * cross + np.cross(u, cross))


def _quat_to_yaw(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.split(q, 4, axis=-1)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    return np.arctan2(siny_cosp, cosy_cosp)


def compute_reference_features(
    clip: MotionClip,
    *,
    anchor_index: int,
    body_indices: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if body_indices is None:
        body_indices = tuple(range(clip.num_bodies))
    anchor_pos = clip.body_pos_w[:, anchor_index]
    anchor_quat = _quat_normalize(clip.body_quat_w[:, anchor_index])
    anchor_vel = clip.body_lin_vel_w[:, anchor_index]
    anchor_ang = clip.body_ang_vel_w[:, anchor_index]

    rel_quat = _quat_mul(_quat_conjugate(anchor_quat)[:, None, :], _quat_normalize(clip.body_quat_w[:, body_indices]))
    rel_pos = _quat_rotate(_quat_conjugate(anchor_quat)[:, None, :], clip.body_pos_w[:, body_indices] - anchor_pos[:, None, :])
    rel_lin_vel = _quat_rotate(_quat_conjugate(anchor_quat)[:, None, :], clip.body_lin_vel_w[:, body_indices])
    rel_ang_vel = _quat_rotate(_quat_conjugate(anchor_quat)[:, None, :], clip.body_ang_vel_w[:, body_indices])

    anchor_lin_body = _quat_rotate(_quat_conjugate(anchor_quat), anchor_vel)
    anchor_ang_body = _quat_rotate(_quat_conjugate(anchor_quat), anchor_ang)
    heading = _quat_to_yaw(anchor_quat).reshape(-1, 1)

    return (
        rel_pos,
        rel_quat,
        rel_lin_vel,
        rel_ang_vel,
        anchor_lin_body,
        anchor_ang_body,
        heading,
    )


def build_base_dataset(
    motion_file: Path,
    output_file: Path,
    *,
    anchor_index: int = 0,
    body_count: int | None = None,
) -> dict[str, float | int]:
    clip = load_motion_clip(motion_file)
    if anchor_index >= clip.num_bodies:
        raise ValueError(f"Anchor index {anchor_index} outside body range {clip.num_bodies}")

    if body_count is None:
        body_indices = tuple(range(clip.num_bodies))
    else:
        body_indices = tuple(range(min(body_count, clip.num_bodies)))

    (
        rel_pos,
        rel_quat,
        rel_lin_vel,
        rel_ang_vel,
        anchor_lin,
        anchor_ang,
        heading,
    ) = compute_reference_features(clip, anchor_index=anchor_index, body_indices=body_indices)

    rel_pos_flat = rel_pos.reshape(clip.num_frames, -1)
    rel_quat_flat = rel_quat.reshape(clip.num_frames, -1)
    rel_lin_flat = rel_lin_vel.reshape(clip.num_frames, -1)
    rel_ang_flat = rel_ang_vel.reshape(clip.num_frames, -1)

    root_delta = clip.body_pos_w[:, anchor_index, :2] - clip.body_pos_w[0, anchor_index, :2]
    heading_sin = np.sin(heading)
    heading_cos = np.cos(heading)

    proprio = np.concatenate([clip.joint_pos, clip.joint_vel], axis=-1)
    last_action = np.concatenate([clip.joint_pos[:1], clip.joint_pos[:-1]], axis=0)
    action = clip.joint_pos.copy()

    ref_obs = np.concatenate(
        [anchor_lin, anchor_ang, rel_pos_flat, rel_quat_flat, rel_lin_flat, rel_ang_flat, last_action],
        axis=-1,
    )
    heading_features = np.concatenate([heading_sin, heading_cos], axis=-1)
    states = np.concatenate(
        [root_delta, heading_features, anchor_lin, anchor_ang, rel_pos_flat, rel_lin_flat, clip.joint_pos, clip.joint_vel],
        axis=-1,
    )

    ref_obs = ref_obs.astype(np.float32)
    proprio = proprio.astype(np.float32)
    last_action = last_action.astype(np.float32)
    action = action.astype(np.float32)
    states = states.astype(np.float32)

    metadata = {
        "fps": clip.fps,
        "anchor_index": anchor_index,
        "body_count": len(body_indices),
        "state_dim": int(states.shape[-1]),
        "ref_obs_dim": int(ref_obs.shape[-1]),
        "proprio_dim": int(proprio.shape[-1]),
        "action_dim": int(action.shape[-1]),
    }

    output_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_file,
        states=states,
        ref_obs=ref_obs,
        proprio=proprio,
        last_action=last_action,
        action=action,
        meta=np.array(json.dumps(metadata)),
    )
    return metadata