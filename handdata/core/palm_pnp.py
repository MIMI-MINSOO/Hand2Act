"""[Step 3] 손바닥 템플릿 5점 PnP → T_cam_hand (mm).

평면 5점이라 pose 해가 두 개(원래/뒤집힌 기울기) 나올 수 있음 (평면 모호성). 세 방법:
- iterative: 이전 pose 가 있으면 useExtrinsicGuess 로 그 근처 해를 찾음. 없으면 ippe 로 시작
- ippe     : 후보 2개를 모두 구해 selection 규칙으로 선택 (+ LM)
- ransac   : solvePnPRansac 은 이상점 제거에만 쓰고, 남은 점으로 ippe 후보를 다시 구해 선택.
             (5점뿐이라 RANSAC 의 pose 를 그대로 쓰면 뒤집힌 해도 inlier 로 통과함)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import Intrinsics
from .geometry import T_from_rvec_tvec, apply_T, rot_angle, rvec_tvec_from_T
from .lifting import select_solution
from .palm_template import PalmTemplate


@dataclass
class PalmPnPResult:
    T_cam_hand: np.ndarray                       # 4x4, mm
    reproj_px: float                             # 5점 RMS (ransac 이면 inlier 만)
    choice: str                                  # guess / single / reproj / temporal / mp_normal / prev / track
    n_candidates: int
    inliers: np.ndarray = field(default_factory=lambda: np.ones(5, bool))


class PalmPnP:
    METHODS = ("iterative", "ippe", "ransac")
    SELECTIONS = ("auto", "prev", "reproj", "track")
    # track: 재투영 / 회전 변화(등속 예측 대비) / MediaPipe 법선의 표준편차와, 한 항의 최대 벌점
    SIGMA_PX, SIGMA_ROT, SIGMA_HINT, MAX_COST, FORGET = 1.5, np.radians(12), np.radians(35), 8.0, 0.9

    def __init__(self, template: PalmTemplate, intr: Intrinsics, method: str = "iterative",
                 selection: str = "auto", refine_lm: bool = True, ransac_px: float = 4.0,
                 max_reproj_px: float = 8.0, prev_max_gap_sec: float = 0.3, depth_range_mm=(0.0, np.inf)):
        if method not in self.METHODS or selection not in self.SELECTIONS:
            raise ValueError(f"method={method} (가능 {self.METHODS}), selection={selection} (가능 {self.SELECTIONS})")
        self.template, self.intr = template, intr
        self.obj = np.ascontiguousarray(template.points, np.float64)
        self.method, self.selection, self.refine_lm = method, selection, refine_lm
        self.ransac_px, self.max_reproj_px, self.prev_max_gap = ransac_px, max_reproj_px, prev_max_gap_sec
        self.depth_range = tuple(depth_range_mm)
        self.reset()

    @classmethod
    def from_config(cls, cfg, template, intr):
        p = cfg.mono.pnp
        return cls(template, intr, p.method, p.selection, p.refine_lm, p.ransac_px, p.max_reproj_px,
                   p.prev_max_gap_sec, p.get("depth_range_mm", (0.0, np.inf)))

    def reset(self) -> None:
        self._prev_T, self._prev_t = None, -np.inf
        self._hyp, self._hyp_t = [], -np.inf          # track: [(R, 각속도, 누적 비용), ...]

    # ------------------------------------------------------------ 내부
    def _rms(self, T, img, mask=slice(None)) -> float:
        e = self.intr.project(apply_T(T, self.obj[mask])) - img[mask]
        return float(np.sqrt(np.mean(np.sum(e ** 2, axis=1))))

    def _in_front(self, T) -> bool:
        return bool(np.all(np.isfinite(T)) and np.all(apply_T(T, self.obj)[:, 2] > 0))

    def _to_front(self, T):
        """평면(z=0) 물체의 카메라 뒤 거울해 → 투영이 똑같은 카메라 앞 pose (R 의 x·y 열과 t 부호 반전)."""
        if np.all(np.isfinite(T)) and np.all(apply_T(T, self.obj)[:, 2] < 0):
            T = T.copy()
            T[:3, :2] *= -1
            T[:3, 3] *= -1
        return T

    def _refine(self, T, img, mask):
        """LM 정밀화. 나빠지면 원래 해 유지."""
        if not self.refine_lm:
            return T
        r, t = rvec_tvec_from_T(T)
        r, t = cv2.solvePnPRefineLM(self.obj[mask], img[mask], self.intr.K, self.intr.dist, r, t)
        T2 = self._to_front(T_from_rvec_tvec(r, t))
        return T2 if self._in_front(T2) and self._rms(T2, img, mask) <= self._rms(T, img, mask) else T

    def candidates(self, img, mask=None) -> list:
        """IPPE 후보 (카메라 앞에 있는 것만) [(T, rms), ...] 재투영 오차 순."""
        mask = np.ones(5, bool) if mask is None else mask
        obj, uv = self.obj[mask], np.ascontiguousarray(img[mask], np.float64)
        # 회전이 정확히 180도(손바닥 정면 등)면 OpenCV IPPE 의 rvec 변환이 깨져 올바른 후보가 사라짐.
        # → 템플릿을 미리 화면 방향에 맞춰 돌려(F) 회전이 작은 문제로 풀고 되돌린다.
        A = np.linalg.lstsq(np.c_[obj[:, :2], np.ones(len(obj))], uv, rcond=None)[0][:2].T   # uv ≈ A·xy + b
        F = np.diag([1.0, -1.0, -1.0, 1.0]) if np.linalg.det(A) < 0 else np.eye(4)           # 손바닥이 카메라를 봄
        B = A @ F[:2, :2]
        th = np.arctan2(B[1, 0] - B[0, 1], B[0, 0] + B[1, 1])
        F[:2, :] = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ F[:2, :]
        n, rvecs, tvecs, _ = cv2.solvePnPGeneric(np.ascontiguousarray(apply_T(F, obj)), uv, self.intr.K,
                                                 self.intr.dist, flags=cv2.SOLVEPNP_IPPE)
        Ts = [self._to_front(T_from_rvec_tvec(r, t) @ F) for r, t in zip(rvecs[:n], tvecs[:n])]
        out = [(T, self._rms(T, img, mask)) for T in Ts if self._in_front(T)]
        return sorted(out, key=lambda c: c[1])

    def _track(self, cands, t, normal_hint) -> int:
        """두 후보를 시간에 걸쳐 함께 추적 (online Viterbi): 한 프레임 판단에 매이지 않고 누적 비용이 작은 쪽."""
        dt = t - self._hyp_t
        old = self._hyp if 0 < dt <= self.prev_max_gap else []
        new = []
        for T, rms in cands:
            R = T[:3, :3]
            emit = min(5 * rms ** 2 / (2 * self.SIGMA_PX ** 2), 4 * self.MAX_COST)
            if normal_hint is not None:
                a = np.arccos(np.clip(R[:, 2] @ normal_hint, -1, 1))
                emit += min(a ** 2 / (2 * self.SIGMA_HINT ** 2), self.MAX_COST)
            cost, omega = emit, np.zeros(3)
            if old:
                opts = []
                for Rh, w, c in old:
                    ang = rot_angle(cv2.Rodrigues(w * dt)[0] @ Rh, R)
                    vel = cv2.Rodrigues(R @ Rh.T)[0].ravel() / dt
                    smooth = rot_angle(Rh, R) < 3 * self.SIGMA_ROT
                    opts.append((self.FORGET * c + min(ang ** 2 / (2 * self.SIGMA_ROT ** 2), self.MAX_COST),
                                 0.5 * w + 0.5 * vel if smooth else np.zeros(3)))
                c, omega = min(opts, key=lambda o: o[0])
                cost = emit + c
            new.append((R, omega, cost))
        lo = min(h[2] for h in new)
        self._hyp, self._hyp_t = [(R, w, c - lo) for R, w, c in new], t
        return int(np.argmin([h[2] for h in new]))

    def _select(self, cands, prev_R, normal_hint, t):
        Rs, errs = [c[0][:3, :3] for c in cands], [c[1] for c in cands]
        if self.selection == "track":
            return self._track(cands, t, normal_hint), "track"
        if len(cands) == 1:
            return 0, "single"
        if self.selection == "prev" and prev_R is not None:
            return int(np.argmin([rot_angle(prev_R, R) for R in Rs])), "prev"
        if self.selection == "auto":
            return select_solution(Rs, errs, prev_R, normal_hint)
        return int(np.argmin(errs)), "reproj"

    def _solve_ippe(self, img, mask, prev_R, normal_hint, t):
        cands = self.candidates(img, mask)
        if not cands:
            return None
        if self.selection == "track":                     # 후보끼리 공정하게 비교하려고 먼저 정밀화
            Ts = [self._refine(T, img, mask) for T, _ in cands]
            cands = [(T, self._rms(T, img, mask)) for T in Ts]
        i, choice = self._select(cands, prev_R, normal_hint, t)
        T = self._refine(cands[i][0], img, mask)
        return PalmPnPResult(T, self._rms(T, img, mask), choice, len(cands), mask.copy())

    def _solve_guess(self, img, prev_T):
        r, t = rvec_tvec_from_T(prev_T)
        ok, r, t = cv2.solvePnP(self.obj, img, self.intr.K, self.intr.dist, r, t, True, cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        T = self._to_front(T_from_rvec_tvec(r, t))
        return PalmPnPResult(T, self._rms(T, img), "guess", 1) if self._in_front(T) else None

    # ------------------------------------------------------------ 한 프레임
    def solve(self, uv5, t: float, normal_hint=None) -> PalmPnPResult | None:
        """uv5: PALM 순서 픽셀 (5,2). normal_hint: 손바닥 법선의 대략 방향(카메라 좌표, 선택)."""
        img = np.ascontiguousarray(uv5, np.float64)
        if not np.all(np.isfinite(img)):
            return None
        prev_T = self._prev_T if (self._prev_T is not None and t - self._prev_t <= self.prev_max_gap) else None
        prev_R = None if prev_T is None else prev_T[:3, :3]
        full = np.ones(5, bool)
        res = None
        if self.method == "iterative" and prev_T is not None:
            res = self._solve_guess(img, prev_T)
            if res is not None and res.reproj_px > self.max_reproj_px:
                res = None                                # 초기값이 나빴던 경우 → 처음부터 다시
        elif self.method == "ransac":
            ok, _, _, inl = cv2.solvePnPRansac(self.obj, img, self.intr.K, self.intr.dist,
                                               reprojectionError=self.ransac_px, flags=cv2.SOLVEPNP_AP3P)
            mask = np.zeros(5, bool)
            if ok and inl is not None:
                mask[np.asarray(inl).reshape(-1)] = True
            res = self._solve_ippe(img, mask if mask.sum() >= 4 else full, prev_R, normal_hint, t)
        if res is None:
            res = self._solve_ippe(img, full, prev_R, normal_hint, t)
        if res is not None and not self.depth_range[0] <= res.T_cam_hand[2, 3] <= self.depth_range[1]:
            return None                                   # 오검출 (배경을 손으로 본 경우 등)
        if res is not None and res.reproj_px <= self.max_reproj_px:    # 믿을 만한 프레임만 다음 초기값으로
            self._prev_T, self._prev_t = res.T_cam_hand, t
        return res
