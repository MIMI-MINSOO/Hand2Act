"""Depth-based reference hand pose for OFFLINE evaluation only (never for control).

Depth gives the visible skin surface, not joint centers, and lateral position still
comes from the same MediaPipe pixels. It is an independent check of metric depth and
motion scale, not an absolute joint ground truth.
"""

from __future__ import annotations

import numpy as np

from .landmarks import PALM

PATCH = 11                       # odd, color pixels
UNIT_M = 1e-4                    # stored patch unit: 0.1 mm, 0 = no depth


def align_depth_to_color(raw, info, K_color, size, uv=None, margin=80):
    """Raw uint16 depth -> float32 depth [m] along the color optical axis (0 = none)."""
    if np.any(np.asarray(info["distortion_coeffs"], float) != 0):
        raise ValueError("nonzero depth distortion is not supported")
    width, height = size
    v, u = np.nonzero(raw)
    if uv is not None:                         # only depth pixels near the hand (same camera body)
        lo, hi = np.nanmin(uv, axis=0) - margin, np.nanmax(uv, axis=0) + margin
        near = (u >= lo[0]) & (u <= hi[0]) & (v >= lo[1]) & (v <= hi[1])
        v, u = v[near], u[near]
    out = np.full(height * width, np.inf, np.float32)
    if len(u):
        K, T = np.asarray(info["K"], float), np.asarray(info["T_color_depth"], float)
        z = raw[v, u] * float(info["depth_scale_m"])
        P = np.column_stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
        P = P @ T[:3, :3].T + T[:3, 3]
        P = P[P[:, 2] > 0]
        x = K_color[0, 0] * P[:, 0] / P[:, 2] + K_color[0, 2]
        y = K_color[1, 1] * P[:, 1] / P[:, 2] + K_color[1, 2]
        for dx in (0, 1):                      # 2x2 splat closes resampling holes
            for dy in (0, 1):
                c, r = np.floor(x).astype(int) + dx, np.floor(y).astype(int) + dy
                ok = (c >= 0) & (c < width) & (r >= 0) & (r < height)
                np.minimum.at(out, r[ok] * width + c[ok], P[ok, 2].astype(np.float32))
    out[~np.isfinite(out)] = 0
    return out.reshape(height, width)


def landmark_patches(depth_m, uv):
    """(21, PATCH, PATCH) uint16 patches [UNIT_M] around the landmark pixels."""
    h = PATCH // 2
    out = np.zeros((len(uv), PATCH, PATCH), np.uint16)
    if not np.isfinite(uv).all():
        return out
    padded = np.pad(depth_m, h)
    for k, (u, v) in enumerate(np.rint(uv).astype(int)):
        if 0 <= u < depth_m.shape[1] and 0 <= v < depth_m.shape[0]:
            out[k] = np.clip(np.rint(padded[v:v + PATCH, u:u + PATCH] / UNIT_M), 0, 65535).astype(np.uint16)
    return out


def landmark_depth(patch, *, near=.15, far=1.5, min_valid=.4, max_spread=.015):
    """Median depth [m] of a patch, or NaN if sparse or straddling a depth edge."""
    z = patch.astype(float).ravel() * UNIT_M
    ok = (z > near) & (z < far)
    if ok.mean() < min_valid:
        return np.nan
    lo, hi = np.percentile(z[ok], [15, 85])
    return float(np.median(z[ok])) if hi - lo <= max_spread else np.nan


def fit_rigid(A, B):
    """Least squares T (B = T A) and per-point residuals."""
    a, b = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - a).T @ (B - b))
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, b - R @ a
    return T, np.linalg.norm(A @ R.T + T[:3, 3] - B, axis=1)


def palm_pose_from_depth(patches, uv, K, palm_model, *, max_residual=.015, min_points=4):
    """-> (T_camera_hand, max residual [m], used points) or None."""
    z = np.array([landmark_depth(patches[k]) for k in PALM])
    use = np.isfinite(z)
    q = np.asarray(uv, float)[PALM]
    P = np.column_stack([(q[:, 0] - K[0, 2]) / K[0, 0] * z, (q[:, 1] - K[1, 2]) / K[1, 1] * z, z])
    while use.sum() >= min_points:
        T, residual = fit_rigid(np.asarray(palm_model)[use], P[use])
        if residual.max() <= max_residual:
            return T, float(residual.max()), int(use.sum())
        use[np.flatnonzero(use)[np.argmax(residual)]] = False
    return None
