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

from ..core.geometry import make_T, parse_axes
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
    def __init__(self, dwell_sec=.10):
        self.closed, self.pending, self.since = False, None, None
        self.dwell_sec = dwell_sec

    def update(self, t, curls):
        """curls: four fingers, optionally followed by the thumb fold score."""
        fingers, thumb = np.asarray(curls[:4]), curls[4:]
        mean = fingers.mean()
        if (mean >= CLOSE_MEAN and fingers.min() >= CLOSE_MIN_FINGER
                and np.all(np.asarray(thumb) >= CLOSE_MIN_THUMB_FOLD)):
            desired = True
        else:
            desired = False if mean <= OPEN_MEAN else None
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


@dataclass
class PalmFistResult:
    T_camera_ee: np.ndarray
    gripper: float
    fist_score: float


class PalmFistController:
    def __init__(self, retarget_cfg, calibration_frames=15, flat_rms_ratio=.06):
        self.flat_rms_ratio = float(flat_rms_ratio)
        self.required = calibration_frames
        self.samples = []
        self.T_hand_plane = None
        self.plane_rms_m = None
        self.gesture = FistGesture()
        self.fist_score = np.nan
        self.axes = (parse_axes(retarget_cfg.tool_axes_in_palm)
                     @ Rotation.from_euler("xyz", retarget_cfg.extra_rpy_deg, degrees=True).as_matrix())
        self.offset = np.asarray(retarget_cfg.tcp_offset, float)

    @property
    def status(self):
        if self.T_hand_plane is None:
            return f"OPEN FLAT HAND: {len(self.samples)}/{self.required}"
        return "FIST: CLOSED" if self.gesture.closed else "FIST: OPEN"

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
