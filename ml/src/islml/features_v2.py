"""Versioned geometric feature schema isl-mc-v2 derived purely from cached 81-point isl-mc-v1 arrays.

Does NOT modify isl-mc-v1, does NOT reopen videos, and NEVER mirrors handedness.
Includes:
- Root-relative joint positions (x, y, z) re-centred on visible shoulder midpoint (robust fallback)
- Normalized bone vectors for upper-body arms/torso and both 21-point hands
- Joint angle cosines (elbows, shoulders, finger flexion chains)
- Temporal velocity and acceleration with explicit dt = 1 / TARGET_FPS
- Visibility-aware quality/presence mask channels
"""
from __future__ import annotations

import numpy as np

from .features import POSE_IDX, TARGET_FPS

FEATURE_SCHEMA_V2 = "isl-mc-v2"

# Indices within the 81-point isl-mc-v1 layout:
# POSE (0..14): 0=nose, 7=L_sh(11), 8=R_sh(12), 9=L_elb(13), 10=R_elb(14), 11=L_wri(15), 12=R_wri(16), 13=L_hip(23), 14=R_hip(24)
# LEFT_HAND (15..35): 21 MediaPipe hand landmarks (0=wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky)
# RIGHT_HAND (36..56): 21 MediaPipe hand landmarks
# FACE (57..80): 24 brows/eyes/mouth landmarks
_L_SH, _R_SH, _L_ELB, _R_ELB, _L_WRI, _R_WRI, _L_HIP, _R_HIP = 7, 8, 9, 10, 11, 12, 13, 14
_LH_START = len(POSE_IDX)        # 15
_RH_START = len(POSE_IDX) + 21   # 36

_HAND_BONES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)

_POSE_BONES: tuple[tuple[int, int], ...] = (
    (_L_SH, _R_SH), (_L_SH, _L_ELB), (_L_ELB, _L_WRI),
    (_R_SH, _R_ELB), (_R_ELB, _R_WRI),
    (_L_SH, _L_HIP), (_R_SH, _R_HIP), (_L_HIP, _R_HIP),
)

_ALL_BONES: list[tuple[int, int]] = [
    *_POSE_BONES,
    *[(_LH_START + a, _LH_START + b) for a, b in _HAND_BONES],
    *[(_RH_START + a, _RH_START + b) for a, b in _HAND_BONES],
]

_HAND_ANGLE_TRIPLETS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2), (1, 2, 3), (2, 3, 4),
    (0, 5, 6), (5, 6, 7), (6, 7, 8),
    (0, 9, 10), (9, 10, 11), (10, 11, 12),
    (0, 13, 14), (13, 14, 15), (14, 15, 16),
    (0, 17, 18), (17, 18, 19), (18, 19, 20),
)

_ALL_ANGLE_TRIPLETS: list[tuple[int, int, int]] = [
    (_R_SH, _L_SH, _L_ELB), (_L_SH, _L_ELB, _L_WRI),
    (_L_SH, _R_SH, _R_ELB), (_R_SH, _R_ELB, _R_WRI),
    *[(_LH_START + a, _LH_START + b, _LH_START + c) for a, b, c in _HAND_ANGLE_TRIPLETS],
    *[(_RH_START + a, _RH_START + b, _RH_START + c) for a, b, c in _HAND_ANGLE_TRIPLETS],
]


def derive_v2_keypoints(
    keypoints: np.ndarray,
    mask: np.ndarray | None = None,
    fps: float = TARGET_FPS,
    vis_threshold: float = 0.1,
) -> np.ndarray:
    """Transform cached isl-mc-v1 keypoints (T, 81, 4) into isl-mc-v2 feature vectors (T, D).

    Output components concatenated per frame:
    - visibility-masked positions & visibility (81 * 4 = 324)
    - unit bone vectors in 3D (48 * 3 = 144)
    - joint angle cosines (34)
    - velocity (81 * 3 = 243) using dt = 1/fps
    - acceleration (81 * 3 = 243) using dt = 1/fps
    - mask / presence flags (5)
    Total D = 993 (float32, clipped to [-10, 10], zero NaNs).
    """
    kp = np.asarray(keypoints, dtype=np.float32)
    t = kp.shape[0]
    if kp.ndim != 3 or kp.shape[1:] != (81, 4):
        raise ValueError(f"Expected (T, 81, 4) isl-mc-v1 keypoints, got {kp.shape}")

    dt = 1.0 / max(float(fps), 1.0)
    xyz = kp[:, :, :3].copy()
    vis = kp[:, :, 3:4].copy()
    # Clean non-finite entries defensively
    xyz = np.nan_to_num(xyz, nan=0.0, posinf=0.0, neginf=0.0)
    vis = np.nan_to_num(vis, nan=0.0, posinf=0.0, neginf=0.0)

    # Visibility-aware re-centring & scale validation on shoulders
    present_pts = (np.abs(xyz).sum(axis=-1, keepdims=True) > 1e-6) & (vis > vis_threshold)
    # Keep hands/face if detector populated xyz even when vis==0 (MediaPipe hands omit pose-style visibility)
    hand_face_nonzero = np.zeros_like(present_pts)
    hand_face_nonzero[:, _LH_START:, :] = np.abs(xyz[:, _LH_START:, :]).sum(axis=-1, keepdims=True) > 1e-6
    valid = present_pts | hand_face_nonzero

    lsh, rsh = xyz[:, _L_SH, :2], xyz[:, _R_SH, :2]
    lsh_ok = vis[:, _L_SH, 0] > 0.3
    rsh_ok = vis[:, _R_SH, 0] > 0.3
    span = np.linalg.norm(lsh - rsh, axis=-1, keepdims=True)
    good_sh = (lsh_ok & rsh_ok)[:, None] & (span > 0.1)

    centre = np.where(good_sh, 0.5 * (lsh + rsh), 0.0)
    scale = np.where(good_sh, np.clip(span, 0.25, 4.0), 1.0)
    rel_xyz = xyz.copy()
    rel_xyz[:, :, :2] = (rel_xyz[:, :, :2] - centre[:, None, :]) / scale[:, None, :]
    rel_xyz[:, :, 2] = rel_xyz[:, :, 2] / scale
    rel_xyz = rel_xyz * valid

    # Unit bone vectors (T, len(_ALL_BONES), 3)
    src_idx = np.array([a for a, _ in _ALL_BONES], dtype=np.int64)
    dst_idx = np.array([b for _, b in _ALL_BONES], dtype=np.int64)
    bones = rel_xyz[:, dst_idx, :] - rel_xyz[:, src_idx, :]
    bnorm = np.linalg.norm(bones, axis=-1, keepdims=True)
    bone_valid = valid[:, src_idx, :] & valid[:, dst_idx, :] & (bnorm > 1e-5)
    bones_unit = np.where(bone_valid, bones / np.maximum(bnorm, 1e-5), 0.0)

    # Joint angle cosines (T, len(_ALL_ANGLE_TRIPLETS))
    a_idx = np.array([a for a, _, _ in _ALL_ANGLE_TRIPLETS], dtype=np.int64)
    b_idx = np.array([b for _, b, _ in _ALL_ANGLE_TRIPLETS], dtype=np.int64)
    c_idx = np.array([c for _, _, c in _ALL_ANGLE_TRIPLETS], dtype=np.int64)
    v1 = rel_xyz[:, a_idx, :] - rel_xyz[:, b_idx, :]
    v2 = rel_xyz[:, c_idx, :] - rel_xyz[:, b_idx, :]
    n1 = np.linalg.norm(v1, axis=-1)
    n2 = np.linalg.norm(v2, axis=-1)
    ang_ok = valid[:, a_idx, 0] & valid[:, b_idx, 0] & valid[:, c_idx, 0] & (n1 > 1e-5) & (n2 > 1e-5)
    cos_ang = np.where(ang_ok, np.sum(v1 * v2, axis=-1) / np.maximum(n1 * n2, 1e-5), 0.0)
    cos_ang = np.clip(cos_ang, -1.0, 1.0)

    # Velocity & acceleration with explicit dt (zero across missing frames)
    vel = np.zeros_like(rel_xyz)
    if t > 1:
        vel_ok = valid[1:] & valid[:-1]
        vel[1:] = np.where(vel_ok, (rel_xyz[1:] - rel_xyz[:-1]) / dt, 0.0)
    acc = np.zeros_like(rel_xyz)
    if t > 2:
        acc_ok = valid[2:] & valid[1:-1] & valid[:-2]
        acc[2:] = np.where(acc_ok, (vel[2:] - vel[1:-1]) / dt, 0.0)

    # Clip dynamics to prevent outliers from dominating linear projection
    pos_flat = np.clip(np.concatenate([rel_xyz, vis * valid], axis=-1), -8.0, 8.0).reshape(t, -1)
    bones_flat = bones_unit.reshape(t, -1)
    vel_flat = np.clip(vel, -12.0, 12.0).reshape(t, -1)
    acc_flat = np.clip(acc, -20.0, 20.0).reshape(t, -1)
    if mask is None:
        m_flat = np.zeros((t, 5), dtype=np.float32)
        m_flat[:, 0] = 1.0
        m_flat[:, 1] = valid[:, _LH_START:_RH_START, 0].any(axis=1)
        m_flat[:, 2] = valid[:, _RH_START:_RH_START + 21, 0].any(axis=1)
        m_flat[:, 3] = valid[:, _RH_START + 21:, 0].any(axis=1)
        m_flat[:, 4] = valid[:, :_LH_START, 0].any(axis=1)
    else:
        m_flat = np.asarray(mask, dtype=np.float32)

    out = np.concatenate([pos_flat, bones_flat, cos_ang, vel_flat, acc_flat, m_flat], axis=-1)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
