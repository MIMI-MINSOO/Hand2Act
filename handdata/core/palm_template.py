"""손바닥 템플릿: PnP 에 쓰는 강체 5점 [0,5,9,13,17] 의 손 좌표계 3D (mm, z=0).

손 좌표계 (geometry.palm_frame 과 동일): 원점 0번(손목), x = 0→9, z = 손바닥 법선(손바닥 쪽), y = z × x
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .camera import Intrinsics
from .geometry import inv_T, palm_frame
from .landmarks import PALM
from .planar_board import board_pose


@dataclass
class PalmTemplate:
    side: str
    points: np.ndarray                      # (5,3) mm, PALM 순서
    meta: dict = field(default_factory=dict)

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(encoding="utf-8", data=json.dumps({
            "units": "mm", "side": self.side, "indices": PALM,
            "points": {str(i): q.tolist() for i, q in zip(PALM, self.points)},
            "frame": "origin=0, x=0->9, z=palm normal (palm side), y=z x x", "meta": self.meta,
        }, indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, path) -> "PalmTemplate":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("units") != "mm" or d.get("indices") != PALM:
            raise ValueError(f"손바닥 템플릿 형식이 아님: {path}")
        return cls(d["side"], np.array([d["points"][str(i)] for i in PALM], float), d.get("meta", {}))


def undistort_px(uv, intr: Intrinsics) -> np.ndarray:
    """왜곡 보정된 픽셀 좌표 (같은 K)."""
    return cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), intr.K, intr.dist,
                               P=intr.K).reshape(-1, 2)


def plane_homography(board_obj, board_img, intr: Intrinsics) -> np.ndarray:
    """H: 책상 평면 mm (x,y) → 왜곡 보정 픽셀. 코너도 keypoint 와 같이 왜곡 보정해야 일관됨."""
    H, _ = cv2.findHomography(np.asarray(board_obj, np.float64)[:, :2], undistort_px(board_img, intr))
    if H is None:
        raise ValueError("homography 계산 실패")
    return H


def pixels_to_plane(uv, H: np.ndarray, intr: Intrinsics) -> np.ndarray:
    """픽셀 → 책상 평면 좌표 (N,3) mm, z=0."""
    q = cv2.perspectiveTransform(undistort_px(uv, intr).reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
    return np.c_[q, np.zeros(len(q))]


def template_from_plane(P5: np.ndarray, side: str, meta: dict | None = None) -> PalmTemplate:
    """책상 평면 위 5점 → 손 좌표계 템플릿."""
    o, R = palm_frame(P5, side)
    pts = (np.asarray(P5, float) - o) @ R
    pts[:, 2] = 0.0
    return PalmTemplate(side, pts, dict(meta or {}))


def make_template(uv21, board_obj, board_img, intr: Intrinsics, side: str,
                  plane_offset_mm: float = 0.0) -> PalmTemplate:
    """책상에 편 손 1장 → 템플릿. plane_offset_mm>0: 관절 중심이 책상에서 뜬 만큼의 시차를 보정."""
    uv5 = np.asarray(uv21, float)[PALM]
    P5 = pixels_to_plane(uv5, plane_homography(board_obj, board_img, intr), intr)
    if plane_offset_mm > 0:
        # 관절은 카메라 쪽으로 떠 있음 → 카메라 중심과 z=0 투영점을 잇는 직선에서 그 높이의 점
        T_cam_world, _ = board_pose(board_obj, board_img, intr)
        C = inv_T(T_cam_world)[:3, 3]
        P5 = P5 + plane_offset_mm / abs(C[2]) * (C - P5)
    t = template_from_plane(P5, side)

    def d(a, b):
        return float(np.linalg.norm(t.points[a] - t.points[b]))

    t.meta = {"method": "homography", "plane_offset_mm": float(plane_offset_mm),
              "wrist_middle_mm": d(0, 2), "palm_width_mm": d(1, 4)}
    return t
