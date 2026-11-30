"""Synthetic depth -> reference pose -> comparison, no camera."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from handdata.apps import depth_compare as dc
from handdata.config import load_config
from handdata.core.camera import Intrinsics
from handdata.core.depth_reference import (align_depth_to_color, landmark_depth, landmark_patches,
                                           palm_pose_from_depth)
from handdata.core.geometry import apply_T, make_T
from handdata.core.landmarks import PALM

ROOT = Path(__file__).resolve().parents[1]
K = np.array([[600., 0, 320.], [0, 600., 240.], [0, 0, 1]])
INFO = {"K": [[500., 0, 318.], [0, 500., 241.], [0, 0, 1.]], "distortion_coeffs": [0.] * 5, "depth_scale_m": .001,
        "T_color_depth": make_T(np.eye(3), [.015, 0, 0]).tolist()}
MODEL = np.array([[0, 0, 0], [.089, -.024, 0], [.09, 0, 0], [.091, .021, 0], [.078, .035, 0]])


def test_alignment_uses_extrinsics_and_rejects_distortion():
    raw = np.zeros((480, 640), np.uint16)
    raw[200:280, 260:380] = 500
    aligned = align_depth_to_color(raw, INFO, K, (640, 480))
    # depth pixel (318,241) is x=0 in depth, x=+15 mm in color: u = 600*.015/.5+320 = 338
    assert aligned[240, 338] == pytest.approx(.5, abs=1e-6)
    assert aligned[240, 338 - 90] == 0
    with pytest.raises(ValueError):
        align_depth_to_color(raw, {**INFO, "distortion_coeffs": [.1, 0, 0, 0, 0]}, K, (640, 480))


def test_edge_and_sparse_patches_are_rejected():
    p = np.full((11, 11), 5000, np.uint16)
    assert landmark_depth(p) == pytest.approx(.5)
    p[:, 5:] = 6000
    assert np.isnan(landmark_depth(p))
    assert np.isnan(landmark_depth(np.zeros((11, 11), np.uint16)))


def plane_depth(T):
    """Color-frame depth image of the palm plane (z=0 of the hand frame)."""
    v, u = np.mgrid[0:480, 0:640]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    n = T[:3, 2]
    return ((n @ T[:3, 3]) / (rays @ n)).astype(np.float32)


def project(P):
    return np.column_stack([K[0, 0] * P[:, 0] / P[:, 2] + K[0, 2], K[1, 1] * P[:, 1] / P[:, 2] + K[1, 2]])


def hand_T(shift=(0, 0, 0)):
    R = cv2.Rodrigues(np.array([.25, -.1, .3]))[0]
    return make_T(R, np.array([-.03, .01, .5]) + shift)


def uv21(T):
    uv = np.full((21, 2), 320.)
    uv[PALM] = project(apply_T(T, MODEL))
    return uv


def test_palm_pose_recovered_with_one_bad_point():
    T = hand_T()
    patches = landmark_patches(plane_depth(T), uv21(T))
    got, residual, used = palm_pose_from_depth(patches, uv21(T), K, MODEL)
    assert used == 5 and np.allclose(got, T, atol=.004)
    patches[PALM[1]] += 1500                                  # 15 cm wrong
    got, residual, used = palm_pose_from_depth(patches, uv21(T), K, MODEL)
    assert used == 4 and np.allclose(got[:3, 3], T[:3, 3], atol=.006)


@pytest.mark.skipif(not (ROOT / "assets/piper/piper_dual.xml").exists(), reason="PiPER assets missing")
def test_compare_measures_known_depth_scale_error(tmp_path):
    cfg = load_config(ROOT / "configs/mono_d415_piper.yaml")
    n, run = 90, tmp_path / "s"
    run.mkdir()
    t = np.arange(n) / 30
    refs = [hand_T((0, 0, -.08 * np.sin(np.pi * i / (n - 1)))) for i in range(n)]
    plane = np.eye(4)
    from handdata.core.geometry import parse_axes
    axes = parse_axes(cfg.retarget.tool_axes_in_palm)
    est = np.array([make_T(T[:3, :3] @ axes, T[:3, 3]) for T in refs])
    z0 = est[0, 2, 3]
    est[:, 2, 3] = z0 + 1.2 * (est[:, 2, 3] - z0)             # RGB overestimates depth motion by 20%
    uv = np.array([uv21(T) for T in refs])
    patches = np.array([landmark_patches(plane_depth(T), q) for T, q in zip(refs, uv)])
    R = np.array([[0., -1, 0], [-1, 0, 0], [0, 0, -1]])
    np.savez(run / "poses.npz", t=t, uv=uv, T_camera_ee=est, valid_camera_pose=np.ones(n, bool),
             state=np.array(["ok"] * n), gripper=np.ones(n), sim_control_enabled=np.ones(n, bool),
             sim_reset_count=np.zeros(n, int), sim_qpos=np.zeros((n, 37)))
    np.savez(run / "depth_patches.npz", patches=patches, depth_minus_color_ms=np.zeros(n))
    Intrinsics(K, np.zeros(5), 640, 480).save(run / "intrinsics_color.json")
    (run / "hand_model.json").write_text(json.dumps({"palm": MODEL.tolist()}))
    (run / "palm_plane.json").write_text(json.dumps({"T_hand_plane": plane.tolist()}))
    (run / "session.json").write_text(json.dumps({"method": "palm-fist", "config": cfg.to_plain(), "physics": False,
                                                  "R_sim_camera_control": R.tolist(), "serial": "X"}))
    out = tmp_path / "o"
    out.mkdir()
    r = dc.compare(run, out)
    assert r["common"] == n and r["segments"] == 1
    assert r["motion_gain_est_over_ref"]["z"] == pytest.approx(1.2, abs=.02)
    assert r["relative_motion_error_mm"]["norm"]["max"] == pytest.approx(16, abs=2)
    assert (out / "errors.csv").exists()


def test_segments_break_on_hold_and_gap():
    t = np.array([0, .03, .06, .09, 1., 1.03])
    use = np.array([1, 1, 0, 1, 1, 1], bool)
    assert dc.split_segments(t, use, np.zeros(6, bool), .4) == [[0, 1, 3], [4, 5]]
    assert dc.split_segments(t, use, np.array([0, 0, 1, 0, 0, 0], bool), .4) == [[0, 1], [4, 5]]
