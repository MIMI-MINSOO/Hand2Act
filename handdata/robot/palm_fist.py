"""Open whole-hand plane reference + palm tracking + full-fist gripper.

Both comparison methods reuse the existing metric palm PnP. Fingers establish
the plane only while flat/open; curling fingers never redefine the pose frame.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..core.filters import QuatOneEuro
from ..core.geometry import R_from_quat, make_T, parse_axes, quat_from_R
from ..core.landmarks import PALM


def finger_curls(points):
    """Four scale/rotation invariant curl scores: 0 straight, 1 strongly folded."""
    p = np.asarray(points, float)
    scores = []
    for m in (5, 9, 13, 17):
        a, b = p[m + 1] - p[m], p[m + 3] - p[m + 1]
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        if denominator < 1e-10:
            return np.full(4, np.nan)
        bend = .5 * (1 - np.clip(a @ b / denominator, -1, 1))
        path = np.linalg.norm(np.diff(p[m:m + 4], axis=0), axis=1).sum()
        reach = np.linalg.norm(p[m + 3] - p[m]) / max(path, 1e-10)
        scores.append(max(bend, np.clip((1 - reach) / .7, 0, 1)))
    return np.asarray(scores)


# Overhead RGB sees the back of the hand, so a real fist hides the fingertips and
# MediaPipe under-estimates curl (ring/pinky about .25-.4). Judge the four-finger
# mean, plus a low per-finger floor so a pinch with straight fingers stays open.
CLOSE_MEAN, OPEN_MEAN = .30, .20
CLOSE_MIN_FINGER = .18
CLOSE_MIN_THUMB_FOLD = .45      # rejects an extended thumb (thumb-up / C-shape)


class FistGesture:
    def __init__(self, dwell_sec=.10, close_mean=None, open_mean=None, min_finger=None, thumb_fold=None):
        self.closed, self.pending, self.since = False, None, None
        self.dwell_sec = dwell_sec
        pick = lambda value, default: default if value is None else float(value)
        self.close_mean, self.open_mean = pick(close_mean, CLOSE_MEAN), pick(open_mean, OPEN_MEAN)
        self.min_finger, self.thumb_fold = pick(min_finger, CLOSE_MIN_FINGER), pick(thumb_fold, CLOSE_MIN_THUMB_FOLD)

    def update(self, t, curls):
        """curls: four fingers, optionally followed by the thumb fold score."""
        fingers, thumb = np.asarray(curls[:4]), curls[4:]
        mean = fingers.mean()
        if (mean >= self.close_mean and fingers.min() >= self.min_finger
                and np.all(np.asarray(thumb) >= self.thumb_fold)):
            desired = True
        else:
            desired = False if mean <= self.open_mean else None
        if desired is None or desired == self.closed:
            self.pending = self.since = None
        else:
            if desired != self.pending:
                self.pending, self.since = desired, t
            if t - self.since >= self.dwell_sec:
                self.closed = desired
                self.pending = self.since = None
        return 0. if self.closed else 1.


class GripHold:
    """Hold the arm while the hand opens/closes: palm PnP jumps when knuckles fold.

    The caller keeps re-anchoring while this returns True, so the pose bias between
    an open hand and a fist never moves the robot. A lingering half-closed hand is
    released after max_hold_sec instead of freezing the arm.
    """

    def __init__(self, max_hold_sec=.6, settle_sec=.15):
        self.max_hold_sec, self.settle_sec = max_hold_sec, settle_sec
        self.reset()

    def reset(self):
        self.since, self.settle_until, self.last_gripper = None, -np.inf, None

    def update(self, t, fist_score, gripper):
        if self.last_gripper is not None and gripper != self.last_gripper:
            self.settle_until = t + self.settle_sec
        self.last_gripper = gripper
        moving = fist_score >= .15 if gripper > .5 else fist_score <= .25
        if not moving:
            self.since = None
        elif self.since is None:
            self.since = t
        return t < self.settle_until or (moving and t - self.since <= self.max_hold_sec)


def thumb_out_2d(uv, min_width=.30):
    """Image-plane thumb position across the palm: 0 = on the index-MCP line, 1 = index-to-pinky
    MCP spacing outside it (thumb side), negative = under the palm. NaN for an edge-on palm.

    From above, a thumb tucked under the palm is hidden and MediaPipe puts its tip near/inside the
    index knuckle; a visible thumb, even lying against the index, is outside. 2026-12-01, 48
    hand-labeled frames of two sessions, both hands: hidden -.12..+.31, visible >= .44 (relaxed
    against the index .71-.77). The 3D thumb_lateral overlapped there and differed per hand.
    """
    q = np.asarray(uv, float)
    across = q[17] - q[5]
    width2 = float(across @ across)
    length = np.linalg.norm(q[9] - q[0])
    if not np.isfinite(width2) or length < 1e-9 or np.sqrt(width2) < min_width * length:
        return np.nan
    return float(-(q[4] - q[5]) @ across / width2)


class ThumbPause:
    """Straight fingers + thumb tucked under the palm = paused; thumb out = active.

    Only a straight hand can change the state: in a fist the thumb is hidden anyway.
    """

    def __init__(self, tuck=.35, out=.42, straight=.20, dwell_sec=.20, release_straight=None):
        self.tuck, self.out, self.straight, self.dwell_sec = tuck, out, straight, dwell_sec
        # 재개(엄지 내밂)에 허용하는 손가락 굽힘. None = straight 와 같음. 2026-12-01 왼손은 편 손도 굽힘
        # .14~.31 이라 .18 기준에선 엄지를 내밀어도 재개가 거의 안 됨 (bi_20261201_001136)
        self.release_straight = straight if release_straight is None else release_straight
        self.reset()

    def reset(self):
        self.paused, self.since, self.paused_at = False, None, -np.inf

    def update(self, t, max_curl, lateral, gripper):
        """-> True while the arm must not move (also during the confirm dwell)."""
        if self.paused and gripper < .5 and t - self.paused_at < .6:
            self.paused, self.since = False, None          # it was the start of a grasp
        if self.paused:
            want = max_curl <= self.release_straight and lateral >= self.out
        else:
            want = max_curl <= self.straight and lateral <= self.tuck
        if not want:
            self.since = None
        elif self.since is None:
            self.since = t
        tucking = want and not self.paused
        if want and t - self.since >= self.dwell_sec:
            self.paused, self.since = not self.paused, None
            if self.paused:
                self.paused_at = t
        return self.paused or tucking


class SteadyPalm:
    """Position from a smoothed palm rotation.

    Five-point planar PnP couples tilt and distance: a few wrong pixels (typically a fist
    rotated thumb-up, whose knuckles hide each other) tilt the palm and throw the depth by
    centimetres. Smooth the rotation first, then solve only the translation. A frame whose
    landmarks do not fit the smoothed rotation is rejected (None), up to max_reject in a row.
    """

    def __init__(self, palm, open_cutoff=1.0, closed_cutoff=.3, gate=.15, max_reject=8, max_gap_sec=.4):
        self.palm, self.gate = np.asarray(palm, float), float(gate)
        self.size = np.linalg.norm(self.palm[2] - self.palm[0])          # wrist - middle knuckle
        self.open_cutoff, self.closed_cutoff = float(open_cutoff), float(closed_cutoff)
        self.max_reject, self.max_gap_sec = max_reject, max_gap_sec
        self.filt = QuatOneEuro(open_cutoff)
        self.reset()

    def reset(self):
        self.filt.reset()
        self.last_t, self.rejects, self.residual = None, 0, np.nan

    def update(self, t, T_camera_hand, xy, gripper):
        """xy: normalized palm landmarks (pixel / f). -> T_camera_palm (rotation smoothed) or None."""
        if self.last_t is not None and t - self.last_t > self.max_gap_sec:
            self.reset()
        self.filt.min_cutoff = self.closed_cutoff if gripper < .5 else self.open_cutoff
        dt = 0. if self.last_t is None else t - self.last_t
        self.last_t = t
        R = R_from_quat(self.filt(quat_from_R(T_camera_hand[:3, :3]), dt))
        X, A, b = self.palm @ R.T, np.zeros((2 * len(xy), 3)), np.zeros(2 * len(xy))
        A[::2, 0], A[::2, 2], A[1::2, 1], A[1::2, 2] = 1., -xy[:, 0], 1., -xy[:, 1]
        b[::2], b[1::2] = xy[:, 0] * X[:, 2] - X[:, 0], xy[:, 1] * X[:, 2] - X[:, 1]
        p = np.linalg.lstsq(A, b, rcond=None)[0]
        Y = X + p
        bad = bool(np.any(Y[:, 2] <= 0))
        if not bad:
            error = np.sqrt(np.mean(np.sum((Y[:, :2] / Y[:, 2:] - xy) ** 2, axis=1)))
            self.residual = float(error * p[2] / self.size)             # fraction of the hand length
            bad = self.residual > self.gate
        if bad and self.rejects < self.max_reject:
            self.rejects += 1
            return None
        self.rejects = 0
        return None if np.any(Y[:, 2] <= 0) else make_T(R, p + R @ self.palm.mean(0))


@dataclass
class PalmFistResult:
    T_camera_ee: np.ndarray
    gripper: float
    fist_score: float


class PalmFistController:
    def __init__(self, retarget_cfg, calibration_frames=15, flat_rms_ratio=.06, fist=None):
        self.flat_rms_ratio = float(flat_rms_ratio)
        self.required = calibration_frames
        self.samples = []
        self.T_hand_plane = None
        self.plane_rms_m = None
        self.gesture = FistGesture(**(fist or {}))
        self.max_curl = self.thumb_lateral = np.nan
        self.fist_score = np.nan
        self.axes = (parse_axes(retarget_cfg.tool_axes_in_palm)
                     @ Rotation.from_euler("xyz", retarget_cfg.extra_rpy_deg, degrees=True).as_matrix())
        self.offset = np.asarray(retarget_cfg.tcp_offset, float)

    @property
    def status(self):
        if self.T_hand_plane is None:
            return f"OPEN FLAT HAND: {len(self.samples)}/{self.required}"
        return "FIST: CLOSED" if self.gesture.closed else "FIST: OPEN"

    def set_reference(self, model):
        """Palm center/axes from the hand model: no open-hand calibration needed.

        Relative teleop is unaffected by a constant frame offset, so the fitted plane
        only adds start-up delay there.
        """
        self.T_hand_plane = make_T(np.eye(3), model.palm.mean(0))
        self.plane_rms_m = None

    def missing(self):
        self.gesture.pending = self.gesture.since = None
        if self.T_hand_plane is None:
            self.samples.clear()

    def update(self, t, T_camera_hand, points):
        p = np.asarray(points, float)
        if p.shape != (21, 3) or not np.isfinite(p).all():
            self.missing()
            return None
        curls = finger_curls(p)
        if not np.isfinite(curls).all():
            self.missing()
            return None
        scale = np.linalg.norm(p[9] - p[0])
        thumb_distance = np.linalg.norm(p[4] - p[PALM].mean(0)) / max(scale, 1e-9)
        thumb_fold = np.clip((.95 - thumb_distance) / .35, 0., 1.)
        gesture_curls = np.r_[curls, thumb_fold]
        self.fist_score = float(np.mean(curls))     # 손가락 4개 평균 굽힘 (판정 기준값)
        g = self.gesture.update(t, gesture_curls)
        # 엄지 끝이 손바닥에서 엄지쪽으로 나온 거리 / 손길이 (좌우 손 공통, 검지 쪽 = +)
        local = (p - T_camera_hand[:3, 3]) @ T_camera_hand[:3, :3]
        self.max_curl = float(curls.max())
        self.thumb_lateral = float(local[4, 1] * np.sign(local[5, 1]) / max(scale, 1e-9))
        if self.T_hand_plane is None:
            local = (p - T_camera_hand[:3, 3]) @ T_camera_hand[:3, :3]
            centered = local - local.mean(0)
            _, singular, vt = np.linalg.svd(centered)
            rms = np.sqrt(np.mean((centered @ vt[-1]) ** 2))
            scale = np.linalg.norm(local[9] - local[0])
            if np.max(curls) > .20 or rms > self.flat_rms_ratio * scale or singular[1] < .1 * scale:
                self.samples.clear()
                return None
            self.samples.append(local)
            if len(self.samples) < self.required:
                return None
            reference = np.median(self.samples, axis=0)
            center = reference.mean(0)
            _, _, vt = np.linalg.svd(reference - center)
            n = vt[-1] if vt[-1, 2] >= 0 else -vt[-1]
            x = reference[9] - reference[0]
            x -= (x @ n) * n
            x /= np.linalg.norm(x)
            origin = reference[PALM].mean(0)
            origin -= ((origin - center) @ n) * n
            self.T_hand_plane = make_T(np.column_stack([x, np.cross(n, x), n]), origin)
            self.plane_rms_m = float(np.sqrt(np.mean(((reference - center) @ n) ** 2)))
        T = T_camera_hand @ self.T_hand_plane
        R = T[:3, :3] @ self.axes
        return PalmFistResult(make_T(R, T[:3, 3] + R @ self.offset), g, self.fist_score)

    def save(self, path):
        if self.T_hand_plane is not None:
            Path(path).write_text(json.dumps({"T_hand_plane": self.T_hand_plane.tolist(),
                                             "calibration_frames": len(self.samples),
                                             "plane_rms_m": self.plane_rms_m,
                                             "note": "open 21-point plane reference; runtime pose uses existing palm PnP"}, indent=2), encoding="utf-8")
