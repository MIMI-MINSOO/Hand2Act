"""카메라 1대 + 손바닥 템플릿 + PnP: 프레임 단위 처리와 저장. 이미지와 분리돼 있어 live·offline·테스트 공용.

    T_world_hand = inv(T_cam_world) · T_cam_hand       (mm)
    T_base_EE    = T_base_world · T_world_hand · T_hand_EE   (absolute)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .core.camera import Intrinsics
from .core.geometry import inv_T, palm_frame, quat_from_R, quat_make_continuous
from .core.landmarks import PALM
from .core.palm_pnp import PalmPnP
from .core.palm_template import PalmTemplate
from .core.pose_smoothing import PoseSmoother
from .core.tracker import HandDetection
from .dataio.episode import save_episode
from .pipeline import FLAG_NAMES, HIGH_REPROJ, NO_HAND, PNP_FAIL, SIDE_MISMATCH
from .robot.mono_retarget import EEMapper, GripperEstimator, xyzw_to_wxyz

INVALID = NO_HAND | PNP_FAIL | HIGH_REPROJ

CONVENTIONS = {
    "pipeline": "mono_palm_pnp (camera x1 + palm template + PnP)",
    "units": "ee_pos / action: meter. T_* 와 gripper_raw(pinch3d): mm",
    "quat": "ee_quat = xyzw, ee_quat_wxyz = wxyz (부호 연속)",
    "action": "[pos(3, m), quat(4, wxyz), gripper(1, 0=closed 1=open)]",
    "T_a_b": "4x4, p_a = T_a_b @ p_b",
    "frames": {
        "cam": "OpenCV 카메라 (x 오른쪽, y 아래, z 앞)",
        "world": "책상 위 보드 (원점 바깥 내부코너, x cols, y rows, z 책상 속)",
        "hand": "원점 0번, x 0->9, z 손바닥 법선(손바닥 쪽), y = z x x",
        "base": "T_base_world (config)", "ee": "T_hand_EE (config)",
    },
    "flags": {str(k): v for k, v in FLAG_NAMES.items()},
}


def _nan(*shape):
    return np.full(shape, np.nan)


@dataclass
class MonoFrame:
    t: float
    flags: int = 0
    reproj_px: float = np.nan
    choice: str = ""
    uv: np.ndarray = field(default_factory=lambda: _nan(21, 2))
    T_cam_hand: np.ndarray = field(default_factory=lambda: _nan(4, 4))          # mm, 필터 전
    T_world_hand: np.ndarray = field(default_factory=lambda: _nan(4, 4))        # mm, 필터 전
    T_world_hand_smooth: np.ndarray = field(default_factory=lambda: _nan(4, 4))  # mm, 필터 후
    T_base_ee: np.ndarray = field(default_factory=lambda: _nan(4, 4))           # mm
    gripper_raw: float = np.nan
    gripper: float = np.nan

    @property
    def valid(self) -> bool:
        return not (self.flags & INVALID)

    @property
    def flag_names(self) -> list:
        return [n for b, n in FLAG_NAMES.items() if self.flags & b]


class MonoPalmPipeline:
    def __init__(self, cfg, intr: Intrinsics, T_cam_world: np.ndarray, template: PalmTemplate):
        if template.side != cfg.hand.side:
            raise ValueError(f"템플릿 손({template.side})과 hand.side({cfg.hand.side})가 다름")
        self.cfg, self.intr, self.template = cfg, intr, template
        self.T_world_cam = inv_T(np.asarray(T_cam_world, float))
        self.pnp = PalmPnP.from_config(cfg, template, intr)
        self.smoother = PoseSmoother(cfg.mono.smoothing, cfg.filter_live)
        self.gripper = GripperEstimator(cfg.mono.gripper, template, intr)
        self.mapper = EEMapper(cfg.mono.ee)

    @classmethod
    def from_files(cls, cfg):
        from .calib.mono_extrinsics import load_extrinsics
        p = cfg.mono.paths
        for k in ("intrinsics", "extrinsics", "template"):
            if not cfg.resolve(p[k]).exists():
                raise SystemExit(f"{p[k]} 가 없음 → 먼저 mono_intrinsics → mono_extrinsics → palm_template 실행")
        return cls(cfg, Intrinsics.load(cfg.resolve(p.intrinsics)), load_extrinsics(cfg.resolve(p.extrinsics)),
                   PalmTemplate.load(cfg.resolve(p.template)))

    def reset(self):
        self.pnp.reset(); self.smoother.reset(); self.mapper.reset()

    def process(self, t: float, det: HandDetection | None) -> MonoFrame:
        r = MonoFrame(t)
        if det is None:
            r.flags |= NO_HAND
            return r
        r.uv = det.uv
        if not det.side_matched:
            r.flags |= SIDE_MISMATCH
        hint = None
        if det.uvz is not None:
            hint = palm_frame(det.uvz[PALM], self.template.side)[1][:, 2]
        res = self.pnp.solve(det.uv[PALM], t, hint)
        if res is None:
            r.flags |= PNP_FAIL
            return r
        r.T_cam_hand, r.reproj_px, r.choice = res.T_cam_hand, res.reproj_px, res.choice
        r.T_world_hand = self.T_world_cam @ res.T_cam_hand
        if res.reproj_px > self.pnp.max_reproj_px:
            r.flags |= HIGH_REPROJ
            return r
        r.gripper_raw, g = self.gripper(det.uv, res.T_cam_hand)
        r.T_world_hand_smooth, r.gripper = self.smoother(t, r.T_world_hand, g)
        r.T_base_ee = self.mapper(r.T_world_hand_smooth)
        return r


class MonoBuffer:
    def __init__(self):
        self.rows: list[MonoFrame] = []

    def add(self, r: MonoFrame) -> None:
        self.rows.append(r)

    def __len__(self):
        return len(self.rows)

    def to_arrays(self) -> dict:
        R, n = self.rows, len(self.rows)

        def stack(name, shape):
            return np.stack([getattr(r, name) for r in R]) if n else np.zeros((0, *shape))

        T = stack("T_base_ee", (4, 4))
        valid = np.array([r.valid for r in R], bool)
        q = _nan(n, 4)
        if valid.any():
            q[valid] = quat_from_R(T[valid][:, :3, :3])
        q = quat_make_continuous(q)
        pos = T[:, :3, 3] / 1000.0
        grip = np.array([r.gripper for r in R], float)
        wxyz = xyzw_to_wxyz(q)
        return {
            "t": np.array([r.t for r in R], float), "valid": valid,
            "flags": np.array([r.flags for r in R], np.int32),
            "action": np.concatenate([pos, wxyz, grip[:, None]], axis=1),
            "ee_pos": pos, "ee_quat": q, "ee_quat_wxyz": wxyz, "gripper": grip,
            "gripper_raw": np.array([r.gripper_raw for r in R], float),
            "reproj_px": np.array([r.reproj_px for r in R], float),
            "choice": np.array([r.choice for r in R], dtype="<U12"),
            "T_cam_hand_mm": stack("T_cam_hand", (4, 4)), "T_world_hand_mm": stack("T_world_hand", (4, 4)),
            "T_world_hand_smooth_mm": stack("T_world_hand_smooth", (4, 4)), "T_base_ee_mm": T,
            "uv": stack("uv", (21, 2)),
        }


def save_mono(out_dir, arrays: dict, cfg, pipe: MonoPalmPipeline, source: dict):
    """<out>/mono_palm.npz + meta.json. ee_pos/ee_quat(xyzw)/gripper/flags 키는 기존 postprocess 와 호환."""
    return save_episode(out_dir, arrays, {
        "conventions": CONVENTIONS, "source": source, "config": cfg.to_plain(),
        "intrinsics": {"K": pipe.intr.K.tolist(), "dist": pipe.intr.dist.tolist(),
                       "size": [pipe.intr.width, pipe.intr.height], "rms": pipe.intr.rms},
        "T_cam_world_mm": inv_T(pipe.T_world_cam).tolist(),
        "template": {"side": pipe.template.side, "points_mm": pipe.template.points.tolist(), **pipe.template.meta},
    }, "mono_palm.npz")
