"""월드 좌표계로 쓰는 평면 보드 (체커보드 기본, ChArUco 선택). 좌표 단위 mm, z=0 평면.

좌표축 규약 (README 에도 명시)
- 원점: 화면 왼쪽 위에 가까운 바깥 내부코너, x: cols 방향, y: rows 방향, z = x × y (카메라에서 멀어지는 쪽)
- findChessboardCorners 가 주는 순서는 촬영 방향에 따라 180° 바뀔 수 있어 canonical_order() 로 고정
"""

from __future__ import annotations

import cv2
import numpy as np

from .board import CharucoTarget
from .camera import Intrinsics
from .geometry import T_from_rvec_tvec, apply_T


def canonical_order(corners: np.ndarray, cols: int, rows: int) -> np.ndarray:
    """(rows*cols,2) 코너 순서를 고정: 거울상 제거 후, 이미지 왼쪽 위에 가까운 쪽이 원점."""
    g = np.asarray(corners, float).reshape(rows, cols, 2)
    ex, ey = g[:, -1].mean(0) - g[:, 0].mean(0), g[-1].mean(0) - g[0].mean(0)
    if ex[0] * ey[1] - ex[1] * ey[0] < 0:            # x → y 회전이 화면에서 반시계 = 거울상
        g = g[:, ::-1]
    if g[0, 0].sum() > g[-1, -1].sum():              # 180° 모호성
        g = g[::-1, ::-1]
    return g.reshape(-1, 2).copy()


class PlanarBoard:
    def __init__(self, cfg):
        w = cfg.world_board
        self.type = w.get("type", "chessboard")
        if self.type == "charuco":
            self._charuco = CharucoTarget(cfg.board)
            self.square_mm = float(cfg.board.square_length) * 1000
        elif self.type == "chessboard":
            self.cols, self.rows, self.square_mm = int(w.cols), int(w.rows), float(w.square_mm)
            if self.cols == self.rows:
                raise ValueError("cols == rows 인 체커보드는 90° 방향이 정해지지 않음")
        else:
            raise ValueError(f"알 수 없는 보드: {self.type}")

    def object_points(self) -> np.ndarray:
        yy, xx = np.mgrid[0:self.rows, 0:self.cols]
        return np.stack([xx, yy, np.zeros_like(xx)], -1).reshape(-1, 3) * self.square_mm

    def detect(self, img: np.ndarray):
        """→ (obj (N,3) mm, img (N,2) px) 또는 None."""
        if self.type == "charuco":
            found = self._charuco.detect(img)
            return None if found is None else (found[0] * 1000.0, found[1])
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        ok, c = cv2.findChessboardCorners(gray, (self.cols, self.rows), flags=(
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE))
        if not ok:
            return None
        c = np.asarray(c, np.float32).reshape(-1, 1, 2)
        g = c.reshape(self.rows, self.cols, 2)
        step = min(np.linalg.norm(np.diff(g, axis=0), axis=2).min(),
                   np.linalg.norm(np.diff(g, axis=1), axis=2).min())
        win = int(np.clip(step * 0.4, 2, 11))        # 이웃 코너를 침범하지 않는 창 크기
        c = cv2.cornerSubPix(gray, c, (win, win), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3))
        return self.object_points(), canonical_order(c.reshape(-1, 2), self.cols, self.rows)


def reproj_errors(obj, img, T_cam_world, intr: Intrinsics) -> np.ndarray:
    return np.linalg.norm(intr.project(apply_T(T_cam_world, obj)) - img, axis=1)


def board_pose(obj, img, intr: Intrinsics):
    """solvePnP → (T_cam_world [mm], 코너별 재투영 오차 px). 평면 두 해 중 재투영이 작은 쪽 + LM."""
    obj, img = np.asarray(obj, np.float64), np.asarray(img, np.float64)
    n, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, img, intr.K, intr.dist, flags=cv2.SOLVEPNP_IPPE)
    best = None
    for r, t in zip(rvecs[:n], tvecs[:n]):
        r, t = cv2.solvePnPRefineLM(obj, img, intr.K, intr.dist, r.copy(), t.copy())
        T = T_from_rvec_tvec(r, t)
        if np.any(apply_T(T, obj)[:, 2] <= 0):
            continue
        e = reproj_errors(obj, img, T, intr)
        if best is None or np.mean(e ** 2) < np.mean(best[1] ** 2):
            best = (T, e)
    if best is None:
        raise ValueError("카메라 앞에 있는 보드 pose 해가 없음")
    return best


def draw_reprojection(img, obs, obj, T_cam_world, intr: Intrinsics, axis_mm: float):
    """검출 코너(초록 원) / 재투영(빨간 십자) / 월드 축."""
    out = img.copy()
    for p, q in zip(np.asarray(obs), intr.project(apply_T(T_cam_world, obj))):
        cv2.circle(out, tuple(int(v) for v in np.round(p)), 6, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.drawMarker(out, tuple(int(v) for v in np.round(q)), (0, 0, 255), cv2.MARKER_CROSS, 8, 1, cv2.LINE_AA)
    rvec, _ = cv2.Rodrigues(np.ascontiguousarray(T_cam_world[:3, :3]))
    cv2.drawFrameAxes(out, intr.K, intr.dist, rvec, T_cam_world[:3, 3].copy(), axis_mm, 3)
    return out
