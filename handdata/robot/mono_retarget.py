"""[Step 4·5] 그리퍼 개폐(0~1)와 손 pose → 로봇 EE pose. 내부 mm, 출력만 m / wxyz."""

from __future__ import annotations

import numpy as np

from ..core.camera import Intrinsics
from ..core.geometry import T_from_xyz_rpy, apply_T, inv_T, make_T, parse_axes, quat_from_R
from ..core.landmarks import INDEX_TIP, MIDDLE_MCP, THUMB_TIP, WRIST
from ..core.palm_template import PalmTemplate

# ======================================================================== 그리퍼


def pinch_ratio_2d(uv21) -> float:
    """방법 A: |p4-p8| / |p0-p9| (픽셀)."""
    uv = np.asarray(uv21, float)
    ref = np.linalg.norm(uv[WRIST] - uv[MIDDLE_MCP])
    return float(np.linalg.norm(uv[THUMB_TIP] - uv[INDEX_TIP]) / ref) if ref > 1e-6 else float("nan")


def pinch_distance_3d(uv21, T_cam_hand, template: PalmTemplate, intr: Intrinsics) -> float:
    """방법 B: 손바닥 5점의 평균 깊이 z 로 p4, p8 을 역투영 (X = z·K⁻¹x, 왜곡 보정) 한 3D 거리 [mm].

    두 손끝이 손바닥과 같은 깊이에 있다고 가정한 근사.
    """
    z = float(apply_T(T_cam_hand, template.points)[:, 2].mean())
    xy = intr.normalized(np.asarray(uv21, float)[[THUMB_TIP, INDEX_TIP]])
    X = np.c_[xy, np.ones(2)] * z
    return float(np.linalg.norm(X[0] - X[1]))


def normalize_gripper(value: float, closed: float, opened: float) -> float:
    """min-max 정규화 + clamp. 0=닫힘, 1=열림."""
    if not np.isfinite(value):
        return float("nan")
    return float(np.clip((value - closed) / max(opened - closed, 1e-9), 0.0, 1.0))


class GripperEstimator:
    def __init__(self, cfg_gripper, template: PalmTemplate, intr: Intrinsics):
        self.method = cfg_gripper.method
        if self.method not in ("ratio2d", "pinch3d"):
            raise ValueError(f"알 수 없는 gripper method: {self.method}")
        self.rng = cfg_gripper[self.method]
        self.template, self.intr = template, intr

    def __call__(self, uv21, T_cam_hand):
        """→ (원시 값, 정규화 0~1)."""
        raw = (pinch_ratio_2d(uv21) if self.method == "ratio2d"
               else pinch_distance_3d(uv21, T_cam_hand, self.template, self.intr))
        return raw, normalize_gripper(raw, self.rng.closed, self.rng.open)


# ======================================================================== EE


def T_from_cfg(c) -> np.ndarray:
    """{xyz_mm, rpy_deg, axes(선택)} → 4x4 [mm]. R = axes · rpy."""
    T = T_from_xyz_rpy(c.get("xyz_mm", [0, 0, 0]), c.get("rpy_deg", [0, 0, 0]))
    if c.get("axes"):
        T[:3, :3] = parse_axes(c["axes"]) @ T[:3, :3]
    return T


class EEMapper:
    """absolute: T_base_EE = T_base_world · T_world_hand · T_hand_EE
    relative: T_EE(t) = T_EE(0) · inv(T_hand(0)) · T_hand(t)     (0 = 첫 유효 프레임)
    """

    def __init__(self, cfg_ee):
        self.mode = cfg_ee.mode
        if self.mode not in ("absolute", "relative"):
            raise ValueError(f"알 수 없는 EE mode: {self.mode}")
        self.T_base_world, self.T_hand_EE = T_from_cfg(cfg_ee.T_base_world), T_from_cfg(cfg_ee.T_hand_EE)
        self.T_EE0 = T_from_cfg(cfg_ee.T_EE0)
        self.reset()

    def reset(self):
        self._T_hand0 = None

    def __call__(self, T_world_hand) -> np.ndarray:
        if self.mode == "absolute":
            return self.T_base_world @ T_world_hand @ self.T_hand_EE
        if self._T_hand0 is None:
            self._T_hand0 = np.array(T_world_hand, float)
        return self.T_EE0 @ inv_T(self._T_hand0) @ T_world_hand


def mm_to_m(T: np.ndarray) -> np.ndarray:
    return make_T(T[:3, :3], T[:3, 3] / 1000.0)


def xyzw_to_wxyz(q) -> np.ndarray:
    return np.roll(np.asarray(q, float), 1, axis=-1)


def ee_action(T_base_ee_mm, gripper: float) -> np.ndarray:
    """→ [x y z (m), qw qx qy qz, gripper]."""
    return np.r_[T_base_ee_mm[:3, 3] / 1000.0, xyzw_to_wxyz(quat_from_R(T_base_ee_mm[:3, :3])), gripper]
