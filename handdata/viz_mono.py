"""mono 파이프라인 overlay 와 시계열 그래프. (OpenCV / matplotlib 기본 글꼴은 한글이 안 되어 화면 글자는 영문)"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .core.camera import Intrinsics
from .core.geometry import apply_T
from .core.landmarks import CONNECTIONS, PALM
from .core.palm_template import PalmTemplate
from .mono_pipeline import MonoFrame
from .viz import draw_axes, put_lines


def draw_mono(img, intr: Intrinsics, r: MonoFrame, template: PalmTemplate, T_cam_world=None,
              axis_mm: float = 60.0) -> np.ndarray:
    """keypoint(빨강 = PnP 5점), 템플릿 재투영(초록 원), 손 좌표축, 월드 축, 상태 글자."""
    out = img.copy()
    if np.all(np.isfinite(r.uv)):
        pts = [tuple(int(v) for v in p) for p in np.round(r.uv)]
        for a, b in CONNECTIONS:
            cv2.line(out, pts[a], pts[b], (0, 200, 255), 2, cv2.LINE_AA)
        for i, p in enumerate(pts):
            cv2.circle(out, p, 5 if i in PALM else 3, (0, 0, 255) if i in PALM else (255, 255, 255), -1)
    if T_cam_world is not None:
        draw_axes(out, intr, T_cam_world, axis_mm, 3)
    if np.all(np.isfinite(r.T_cam_hand)):
        draw_axes(out, intr, r.T_cam_hand, axis_mm, 3)
        for p in np.round(intr.project(apply_T(r.T_cam_hand, template.points))):
            cv2.circle(out, (int(p[0]), int(p[1])), 8, (0, 255, 0), 2)
    lines = [f"t={r.t:6.2f}s  {'VALID' if r.valid else 'INVALID'}  {' '.join(r.flag_names)}",
             f"reproj={r.reproj_px:5.2f}px  choice={r.choice}"]
    if r.valid:
        p = r.T_base_ee[:3, 3] / 1000.0
        lines += [f"EE[base] x={p[0]:+.3f} y={p[1]:+.3f} z={p[2]:+.3f} m",
                  f"cam depth={r.T_cam_hand[2, 3]:.0f}mm  gripper={r.gripper:.2f} (raw {r.gripper_raw:.2f})"]
    put_lines(out, lines, (80, 255, 80) if r.valid else (80, 80, 255))
    return out


def plot_series(arrays: dict, path, max_reproj_px: float, title: str = "") -> Path:
    """위치 / 회전(rotvec, 평균 자세 기준 → ±180도 넘김이 적음) / gripper / reproj 시계열 png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t, v = arrays["t"], arrays["valid"].astype(bool)
    raw = arrays["T_world_hand_mm"]
    sm = arrays["T_world_hand_smooth_mm"]
    fig, ax = plt.subplots(4, 1, figsize=(11, 11), sharex=True, constrained_layout=True)
    colors = ["#c0392b", "#27865a", "#2c5fa8"]
    for k, c in enumerate(colors):
        ax[0].plot(t, np.where(v, raw[:, k, 3], np.nan), color=c, alpha=0.35, lw=0.8)
        ax[0].plot(t, sm[:, k, 3], color=c, lw=1.5, label="xyz"[k])
    ax[0].set_ylabel("hand position\nin world [mm]")
    rot = np.full((len(t), 3), np.nan)
    if v.any():
        Rm = Rotation.from_matrix(sm[v][:, :3, :3])
        rot[v] = np.degrees((Rm.mean().inv() * Rm).as_rotvec())
    for k, c in enumerate(colors):
        ax[1].plot(t, rot[:, k], color=c, lw=1.5, label=f"r{'xyz'[k]}")
    ax[1].set_ylabel("rotation from\nmean pose [deg]")
    ax[2].plot(t, arrays["gripper"], color="#6c3483", lw=1.5, label="gripper (0 closed, 1 open)")
    ax[2].set_ylim(-0.05, 1.05)
    ax[2].set_ylabel("gripper")
    ax[3].plot(t, arrays["reproj_px"], color="#555555", lw=1.0, label="reproj RMS")
    ax[3].axhline(max_reproj_px, color="#c0392b", ls="--", lw=1, label="threshold")
    ax[3].set_ylabel("reproj [px]")
    ax[3].set_xlabel("time [s]")
    bad = np.concatenate([[False], ~v, [False]]).astype(int)
    for a, b in zip(np.where(np.diff(bad) == 1)[0], np.where(np.diff(bad) == -1)[0]):
        for x in ax:
            x.axvspan(t[a], t[min(b, len(t) - 1)], color="0.85", lw=0)
    for x in ax:
        x.legend(loc="upper right", fontsize=8, ncol=3)
        x.grid(alpha=0.25)
    ax[0].set_title(f"{title}  (thin = raw, thick = smoothed, gray = invalid)", fontsize=10)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p
