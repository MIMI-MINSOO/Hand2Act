"""손 pose 실시간 smoothing: none | ema | one_euro. 위치는 EMA/One Euro, 회전은 quaternion slerp."""

from __future__ import annotations

import numpy as np

from .filters import PoseFilter
from .geometry import R_from_quat, make_T, quat_from_R, quat_slerp


class EmaPose:
    def __init__(self, alpha: float):
        self.alpha = float(alpha)
        self.reset()

    def reset(self):
        self._p = self._q = self._g = None

    def __call__(self, t, pos, quat, grip):
        pos, quat = np.asarray(pos, float), np.asarray(quat, float)
        if self._p is None:
            self._p, self._q, self._g = pos.copy(), quat.copy(), float(grip)
        else:
            a = self.alpha
            self._p = a * pos + (1 - a) * self._p
            self._q = quat_slerp(self._q, quat, a)
            self._g = a * float(grip) + (1 - a) * self._g
        return self._p.copy(), self._q.copy(), self._g


class PoseSmoother:
    """T(mm) 와 gripper 를 받아 같은 형식으로 반환. 기존 PoseFilter 의 위치 파라미터가 m 기준이라 내부에서만 m 로 바꿈."""

    def __init__(self, cfg_smoothing, cfg_one_euro):
        kind = cfg_smoothing.type
        if kind not in ("none", "ema", "one_euro"):
            raise ValueError(f"알 수 없는 smoothing: {kind}")
        self.f = {"none": lambda: None, "ema": lambda: EmaPose(cfg_smoothing.ema_alpha),
                  "one_euro": lambda: PoseFilter(cfg_one_euro)}[kind]()
        self.reset_gap = float(cfg_smoothing.reset_gap_sec)
        self._last_t = None

    def reset(self):
        self._last_t = None
        if self.f is not None:
            self.f.reset()

    def __call__(self, t: float, T: np.ndarray, grip: float):
        if self.f is None:
            return T.copy(), float(grip)
        if self._last_t is not None and t - self._last_t > self.reset_gap:
            self.f.reset()
        self._last_t = t
        p, q, g = self.f(t, T[:3, 3] / 1000.0, quat_from_R(T[:3, :3]), grip)
        return make_T(R_from_quat(q), p * 1000.0), float(g)
