"""mono 손바닥 PnP: 합성 데이터 테스트 (카메라·MediaPipe 불필요).

오차 표까지 보려면:  python -m pytest tests/test_mono_palm.py -s
"""

import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from handdata.calib.mono_extrinsics import save_extrinsics
from handdata.config import load_config
from handdata.core.geometry import (T_from_rvec_tvec, apply_T, inv_T, make_T, quat_make_continuous, rot_angle,
                                    rvec_tvec_from_T)
from handdata.core.landmarks import PALM
from handdata.core.palm_pnp import PalmPnP
from handdata.core.palm_template import PalmTemplate, template_from_plane
from handdata.core.pose_smoothing import EmaPose, PoseSmoother
from handdata.core.tracker import HandDetection
from handdata.mono_pipeline import MonoBuffer, MonoPalmPipeline, save_mono
from handdata.pipeline import HIGH_REPROJ, NO_HAND
from handdata.robot.mono_retarget import (EEMapper, ee_action, normalize_gripper, pinch_distance_3d, pinch_ratio_2d)

from .synthetic import _RIGHT_HAND, camera

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs/mono_palm.yaml"
HAND_MM = _RIGHT_HAND * np.array([1, 1, 0]) * 1000.0
TEMPLATE = template_from_plane(HAND_MM[PALM], "right")
INTR = camera(1280, 720, 900.0, dist=[0.08, -0.12, 0.001, -0.0005, 0.02])
# 손바닥이 카메라를 정면으로 봄: 손가락은 화면 위(-y), 손바닥 법선은 카메라 쪽(-z)
R_FRONT = np.stack([[0, -1, 0], [-1, 0, 0], [0, 0, -1.0]], axis=1)


def pose(tilt_deg=0.0, xyz=(20.0, 40.0, 500.0), axis=(0.8, 0.6, 0.0)):
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    return make_T(Rotation.from_rotvec(np.radians(tilt_deg) * ax).as_matrix() @ R_FRONT, xyz)


def project_cv(T, pts=TEMPLATE.points):
    r, t = rvec_tvec_from_T(T)
    return cv2.projectPoints(np.ascontiguousarray(pts), r, t, INTR.K, INTR.dist)[0].reshape(-1, 2)


def errors(T, T_gt):
    """→ (광축 방향 오차, 수직 방향 오차 [mm], 회전 오차 [deg])"""
    d = T[:3, 3] - T_gt[:3, 3]
    return abs(d[2]), np.linalg.norm(d[:2]), np.degrees(rot_angle(T[:3, :3], T_gt[:3, :3]))


def solver(method="ippe", selection="reproj", **kw):
    return PalmPnP(TEMPLATE, INTR, method, selection, max_reproj_px=kw.pop("max_reproj_px", 1e9), **kw)


def run_trials(tilt, noise, with_prev, n=200, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        T = pose(tilt, xyz=(rng.uniform(-80, 80), rng.uniform(-20, 80), rng.uniform(400, 600)))
        s = solver("ippe", "prev" if with_prev else "reproj")
        if with_prev:                                     # 직전 프레임 pose: GT 에서 몇 도·몇 mm 다름
            s._prev_T = make_T(Rotation.from_rotvec(np.radians(4) * rng.normal(0, 0.6, 3)).as_matrix() @ T[:3, :3],
                               T[:3, 3] + rng.normal(0, 5, 3))
            s._prev_t = 0.0
        r = s.solve(project_cv(T) + rng.normal(0, noise, (5, 2)), 0.033)
        out.append(errors(r.T_cam_hand, T))
    return np.array(out)


# ======================================================================== PnP


def test_noise_table_axial_vs_lateral_and_tilt():
    print("\n  자세   노이즈 이전pose | 광축 med/p95 mm | 수직 med/p95 mm | 회전 med/p95 deg | 뒤집힘(>15deg)")
    res = {}
    for name, tilt in (("정면 0도", 0), ("비스듬 45도", 45)):
        for noise in (0, 1, 2):
            for prev in (False, True):
                e = run_trials(tilt, noise, prev)
                res[tilt, noise, prev] = e
                m, p = np.median(e, 0), np.percentile(e, 95, axis=0)
                print(f"  {name:9s} {noise}px    {'있음' if prev else '없음'} | {m[0]:6.2f} / {p[0]:6.2f} | "
                      f"{m[1]:6.2f} / {p[1]:6.2f} | {m[2]:6.2f} / {p[2]:6.2f} | {100 * np.mean(e[:, 2] > 15):4.1f}%")
    for tilt in (0, 45):
        assert res[tilt, 0, False].max(0)[0] < 0.5 and res[tilt, 0, False].max(0)[1] < 0.1
        assert np.median(res[tilt, 1, True][:, 0]) > np.median(res[tilt, 1, True][:, 1])     # 깊이가 더 부정확
        for noise in (1, 2):
            assert np.median(res[tilt, noise, True][:, 1]) < 5.0
    # 정면: 기울기가 잘 안 보여 회전이 전반적으로 흐려짐. 비스듬: 이전 pose 가 없으면 크게 뒤집힘, 있으면 안 뒤집힘
    assert np.median(res[0, 1, True][:, 2]) > 3 * np.median(res[45, 1, True][:, 2])
    assert np.mean(res[45, 1, False][:, 2] > 45) > 0.05 and np.mean(res[45, 1, True][:, 2] > 45) == 0


def sequence(n=300, noise=1.0, seed=0):
    """손이 정면을 지나며 좌우로 ±50도 기우는 연속 동작 (30fps)."""
    rng = np.random.default_rng(seed)
    for k in range(n):
        th = 2 * np.pi * k / 150
        T = pose(50 * np.sin(th), xyz=(60 * np.sin(th / 2), 40, 500 + 60 * np.cos(th)), axis=(0.3, 0.95, 0))
        yield k / 30, T, project_cv(T) + rng.normal(0, noise, (5, 2))


CASES = {"iterative(guess)": ("iterative", "auto"), "ippe+auto": ("ippe", "auto"), "ippe+prev": ("ippe", "prev"),
         "ippe+reproj": ("ippe", "reproj"), "ransac+auto": ("ransac", "auto"),
         "ippe+track": ("ippe", "track")}


def test_sequence_flip_count_per_method():
    print("\n  방법               노이즈 | 뒤집힘(>20deg) 프레임 | 회전 med / p95 deg | 광축 med mm | 수직 med mm")
    bad = {}
    cases = [(k, v, False) for k, v in CASES.items()]
    cases += [("ippe+auto+법선", ("ippe", "auto"), True), ("ippe+track+법선", ("ippe", "track"), True)]
    for noise in (0.0, 1.0, 2.0):
        for name, (m, sel), use_hint in cases:
            e = []
            for seed in range(2):
                s, rng = solver(m, sel), np.random.default_rng(100 + seed)
                # MediaPipe 법선 흉내: 실제 법선에서 고정 편향 + 프레임 노이즈 (합쳐서 수십 도)
                bias = Rotation.from_rotvec(np.radians(20) * rng.normal(0, 0.6, 3)).as_matrix()
                for t, T, uv in sequence(noise=noise, seed=seed):
                    h = Rotation.from_rotvec(np.radians(12) * rng.normal(0, 0.6, 3)).as_matrix() @ bias @ T[:3, 2]
                    e.append(errors(s.solve(uv, t, h if use_hint else None).T_cam_hand, T))
            e = np.array(e)
            bad[name, noise] = np.mean(e[:, 2] > 20)
            print(f"  {name:18s} {noise:.0f}px   | {100 * bad[name, noise]:5.1f}%                | "
                  f"{np.median(e[:, 2]):5.2f} / {np.percentile(e[:, 2], 95):6.2f}     | {np.median(e[:, 0]):6.2f}     | "
                  f"{np.median(e[:, 1]):5.2f}")
    assert bad["iterative(guess)", 0.0] == 0 and bad["ippe+track", 0.0] == 0
    assert bad["ippe+reproj", 2.0] > 0                      # 재투영만으로는 뒤집힘이 생긴다는 확인
    assert bad["ippe+track", 1.0] < bad["ippe+prev", 1.0]   # 가까운 쪽 선택은 정면을 지나며 잘못된 가지로 갈 수 있음
    assert bad["ippe+track+법선", 2.0] <= bad["ippe+track", 2.0]


def test_exactly_frontal_palm_is_solved():
    """정확히 정면(회전 180도)에서 OpenCV IPPE 의 후보가 깨지는 문제 회귀 테스트."""
    for spin in (0, 30, 90, 180, 270):
        T = pose(0)
        T[:3, :3] = Rotation.from_euler("z", spin, degrees=True).as_matrix() @ T[:3, :3]
        assert errors(solver("ippe", "reproj").solve(project_cv(T), 0.0).T_cam_hand, T)[2] < 0.1
        B = T.copy()
        B[:3, :3] = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])                # 손등이 정면
        assert errors(solver("ippe", "reproj").solve(project_cv(B), 0.0).T_cam_hand, B)[2] < 0.1


def test_ransac_rejects_one_bad_point():
    T = pose(35)
    uv = project_cv(T) + np.random.default_rng(1).normal(0, 0.3, (5, 2))
    uv[3] += [40, -30]                                       # ring MCP 오검출
    r = solver("ransac", "prev")
    r._prev_T, r._prev_t = pose(32), 0.0
    res = r.solve(uv, 0.03)
    assert not res.inliers[3] and res.inliers.sum() == 4
    ax, lat, deg = errors(res.T_cam_hand, T)
    plain = errors(solver("ippe", "reproj").solve(uv, 0.0).T_cam_hand, T)
    assert lat < 5 and deg < 10 and ax < plain[0] + 1e-6


def test_solution_always_in_front_of_camera():
    rng = np.random.default_rng(3)
    for m, sel in CASES.values():
        for _ in range(60):
            T = pose(rng.uniform(-70, 70), xyz=(rng.uniform(-100, 100), rng.uniform(-60, 60), rng.uniform(250, 800)),
                     axis=rng.normal(size=3))
            res = solver(m, sel).solve(project_cv(T) + rng.normal(0, 2, (5, 2)), 0.0)
            assert res is None or np.all(apply_T(res.T_cam_hand, TEMPLATE.points)[:, 2] > 0)


def test_depth_range_rejects_false_detection():
    s = solver(depth_range_mm=(150, 1500))
    assert s.solve(project_cv(pose(30, xyz=(0, 0, 3000.0))), 0.0) is None
    assert s.solve(project_cv(pose(30)), 0.1) is not None


def test_planar_mirror_solution_is_converted():
    """카메라 뒤 거울해 → 앞쪽 pose 로 바꿔도 회전행렬이고 투영이 같음."""
    s, T = solver(), pose(30)
    M = T.copy()
    M[:3, :2] *= -1
    M[:3, 3] *= -1                                             # T 의 거울해 (카메라 뒤)
    back = s._to_front(M)
    assert np.allclose(back, T) and np.linalg.det(M[:3, :3]) == pytest.approx(1.0)
    assert np.allclose(INTR.project(apply_T(M, TEMPLATE.points)), INTR.project(apply_T(T, TEMPLATE.points)), atol=1e-6)


def test_bad_frame_not_used_as_next_guess():
    s = solver("iterative", "auto", max_reproj_px=8.0)
    T = pose(30)
    s.solve(project_cv(T), 0.0)
    garbage = np.random.default_rng(0).uniform([0, 0], [1280, 720], (5, 2))
    r = s.solve(garbage, 0.033)
    assert r is None or r.reproj_px > 8.0
    assert np.allclose(s._prev_T, T, atol=1e-2)
    assert errors(s.solve(project_cv(T), 0.066).T_cam_hand, T)[2] < 0.1


# ======================================================================== SE(3) / quaternion


def test_se3_compose_and_inverse():
    rng = np.random.default_rng(0)
    for _ in range(20):
        A, B = (make_T(Rotation.random(random_state=int(rng.integers(1e6))).as_matrix(), rng.normal(0, 300, 3))
                for _ in range(2))
        P = rng.normal(0, 100, (7, 3))
        assert np.allclose(A @ inv_T(A), np.eye(4), atol=1e-9)
        assert np.allclose(inv_T(A @ B), inv_T(B) @ inv_T(A), atol=1e-9)
        assert np.allclose(apply_T(A @ B, P), apply_T(A, apply_T(B, P)))
        assert np.allclose(T_from_rvec_tvec(*rvec_tvec_from_T(A)), A, atol=1e-9)


def test_quaternion_sign_continuity():
    q = Rotation.from_euler("y", np.linspace(0, 720, 200)[:, None], degrees=True).as_quat()
    flip = q.copy()
    flip[::3] *= -1
    flip[50] = np.nan
    c = quat_make_continuous(flip)
    ok = ~np.isnan(c).any(1)
    assert np.all(np.sum(c[ok][1:] * c[ok][:-1], axis=1) > 0)
    e = EmaPose(0.3)                                          # 부호가 뒤집힌 입력이 와도 slerp 가 먼 쪽으로 돌지 않음
    for k in range(60):
        _, qs, _ = e(k / 30, np.zeros(3), (-1) ** k * Rotation.from_euler("x", k, degrees=True).as_quat(), 0.5)
    assert rot_angle(Rotation.from_quat(qs).as_matrix(), Rotation.from_euler("x", 59, degrees=True).as_matrix()) < np.radians(5)


@pytest.mark.parametrize("kind", ["none", "ema", "one_euro"])
def test_smoothing_reduces_static_jitter(kind):
    cfg = load_config(CFG_PATH, [f"mono.smoothing.type={kind}"])
    s = PoseSmoother(cfg.mono.smoothing, cfg.filter_live)
    rng, T = np.random.default_rng(0), pose(20)
    raw, out = [], []
    for k in range(200):
        Tn = make_T(Rotation.from_rotvec(rng.normal(0, 0.02, 3)).as_matrix() @ T[:3, :3], T[:3, 3] + rng.normal(0, 2, 3))
        raw.append(Tn[:3, 3])
        out.append(s(k / 30, Tn, 0.5)[0][:3, 3])
    r = np.std(np.array(out)[30:], 0).mean() / np.std(np.array(raw)[30:], 0).mean()
    assert r == pytest.approx(1.0) if kind == "none" else r < 0.7
    assert np.allclose(np.mean(out, 0), T[:3, 3], atol=1.0)                    # mm 단위 유지


# ======================================================================== 그리퍼 / EE


def test_gripper_methods():
    T = pose(0)
    for gap in (20.0, 60.0, 100.0):
        hand = HAND_MM.copy()
        mid = (hand[4] + hand[8]) / 2
        u = (hand[8] - hand[4]) / np.linalg.norm(hand[8] - hand[4])
        hand[4], hand[8] = mid - u * gap / 2, mid + u * gap / 2
        uv = project_cv(T, hand)
        assert pinch_distance_3d(uv, T, TEMPLATE, INTR) == pytest.approx(gap, rel=0.02)
        assert pinch_ratio_2d(uv) == pytest.approx(gap / np.linalg.norm(hand[9] - hand[0]), rel=0.03)
    assert normalize_gripper(5, 20, 100) == 0 and normalize_gripper(500, 20, 100) == 1
    assert normalize_gripper(60, 20, 100) == pytest.approx(0.5) and np.isnan(normalize_gripper(np.nan, 20, 100))


def test_ee_absolute_and_relative():
    cfg = load_config(CFG_PATH)
    H0, H1 = pose(10), pose(25, xyz=(50, 20, 450))
    m = EEMapper(cfg.mono.ee)
    assert np.allclose(m(H0), m.T_base_world @ H0 @ m.T_hand_EE)
    cfg = load_config(CFG_PATH, ["mono.ee.mode=relative"])
    m = EEMapper(cfg.mono.ee)
    assert np.allclose(m(H0), m.T_EE0)                                             # 첫 프레임 = 시작 EE
    assert np.allclose(m(H1), m.T_EE0 @ inv_T(H0) @ H1)
    W = pose(40, xyz=(100, -30, 200))                                              # 월드(보드) 위치와 무관해야 함
    m2 = EEMapper(cfg.mono.ee)
    m2(W @ H0)
    assert np.allclose(m2(W @ H1), m(H1), atol=1e-9)
    a = ee_action(make_T(np.eye(3), [400, 0, 250]), 0.3)
    assert np.allclose(a, [0.4, 0, 0.25, 1, 0, 0, 0, 0.3])                         # m, wxyz


# ======================================================================== 파이프라인


def run_cli(*args):
    r = subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, encoding="utf-8",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert r.returncode == 0, r.stdout + r.stderr[-2000:]
    return r.stdout


@pytest.mark.parametrize("app", ["mono_run", "mono_live"])
def test_video_apps_run_headless(tmp_path, app):
    """MediaPipe 실제 호출 포함: 손 없는 영상으로 mp4 처리 / 실시간 루프가 끝까지 도는지 (한글 경로)."""
    if not (ROOT / "assets/hand_landmarker.task").exists():
        pytest.skip("MediaPipe 모델 없음")
    d = tmp_path / "한글"
    d.mkdir()
    vw = cv2.VideoWriter(str(d / "blank.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    for _ in range(12):
        vw.write(np.full((720, 1280, 3), 120, np.uint8))
    vw.release()
    INTR.save(d / "K.json")
    save_extrinsics(d / "E.json", make_T(np.eye(3), [0, 0, 700]), np.zeros(3), {})
    TEMPLATE.save(d / "T.json")
    sets = ["--set", *(f"mono.paths.{k}={(d / v).as_posix()}" for k, v in
                       (("intrinsics", "K.json"), ("extrinsics", "E.json"), ("template", "T.json")))]
    if app == "mono_live":
        run_cli("handdata.apps.mono_live", "--camera", str(d / "blank.mp4"), "--no-window", *sets)
        return
    run_cli("handdata.apps.mono_run", "--video", str(d / "blank.mp4"), "--out", str(d / "out"), *sets)
    assert {p.name for p in (d / "out").iterdir()} == {"mono_palm.npz", "meta.json", "overlay.mp4", "series.png"}
    z = np.load(d / "out" / "mono_palm.npz")
    assert len(z["t"]) == 12 and not z["valid"].any() and np.all(z["flags"] == NO_HAND)


def make_det(T, noise=0.0, rng=None):
    uv = project_cv(T, HAND_MM)
    if noise:
        uv = uv + rng.normal(0, noise, uv.shape)
    return HandDetection(uv, np.c_[uv, apply_T(T, HAND_MM)[:, 2]], HAND_MM / 1000, "right", 0.9, True)


def test_pipeline_world_frame_flags_and_save(tmp_path):
    cfg = load_config(CFG_PATH, ["mono.smoothing.type=none"])
    T_cam_world = make_T(Rotation.from_euler("x", 25, degrees=True).as_matrix(), [-60, 20, 700])
    pipe = MonoPalmPipeline(cfg, INTR, T_cam_world, TEMPLATE)
    buf = MonoBuffer()
    for k in range(20):
        T = pose(20 + k, xyz=(k * 3, 10, 480))
        r = pipe.process(k / 30, None if k == 5 else make_det(T))
        buf.add(r)
        if k != 5:
            assert r.valid and np.allclose(r.T_world_hand, inv_T(T_cam_world) @ T, atol=0.2)
            assert np.allclose(r.T_base_ee, pipe.mapper.T_base_world @ r.T_world_hand @ pipe.mapper.T_hand_EE)
    bad = make_det(pose(30))
    bad.uv[PALM] += np.random.default_rng(0).normal(0, 15, (5, 2))
    r = pipe.process(0.8, bad)
    buf.add(r)
    assert r.flags & HIGH_REPROJ and not r.valid and np.isfinite(r.reproj_px)
    arr = buf.to_arrays()
    assert arr["flags"][5] == NO_HAND and arr["valid"].sum() == 19 and arr["action"].shape == (21, 8)
    assert np.isnan(arr["action"][5]).all()
    w = arr["action"][0, 3:7]
    assert np.allclose(Rotation.from_quat(np.roll(w, -1)).as_matrix(), buf.rows[0].T_base_ee[:3, :3])
    assert np.allclose(arr["action"][0, :3] * 1000, buf.rows[0].T_base_ee[:3, 3])
    p = save_mono(tmp_path, arr, cfg, pipe, {"x": 1})
    r = run_cli("handdata.apps.mono_replay", str(tmp_path), "--headless")
    assert "21 frames" in r and "19" in r
    z = np.load(p)
    assert set(("t", "valid", "reproj_px", "action")) <= set(z.files)
    import json
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))["mono_palm"]
    assert meta["conventions"]["pipeline"].startswith("mono_palm") and meta["n_valid"] == 19


def test_template_roundtrip_and_side_check(tmp_path):
    TEMPLATE.save(tmp_path / "t.json")
    t = PalmTemplate.load(tmp_path / "t.json")
    assert np.allclose(t.points, TEMPLATE.points) and t.side == "right"
    assert np.allclose(t.points[0], 0) and abs(t.points[2, 1]) < 1e-9 and t.points[2, 0] > 0     # x = 0→9
    with pytest.raises(ValueError):
        MonoPalmPipeline(load_config(CFG_PATH, ["hand.side=left"]), INTR, np.eye(4), t)


def test_mujoco_replay_applies_pose():
    import mujoco
    from handdata.apps.mono_replay import apply_frame, build_model
    model = build_model(ROOT / "assets/demo_arm.xml")
    data = mujoco.MjData(model)
    act = ee_action(make_T(Rotation.from_euler("z", 90, degrees=True).as_matrix(), [400, 50, 300]), 1.0)
    apply_frame(model, data, "target", act, True)
    bid = model.body("target").id
    assert np.allclose(data.xpos[bid], [0.4, 0.05, 0.3]) and np.allclose(data.xmat[bid].reshape(3, 3)[:, 0], [0, 1, 0], atol=1e-6)
    open_gap = np.ptp([data.geom_xpos[model.geom(f"replay_jaw_{s}").id] for s in "lr"], axis=0).max()
    act[7] = 0.0
    apply_frame(model, data, "target", act, True)
    assert np.ptp([data.geom_xpos[model.geom(f"replay_jaw_{s}").id] for s in "lr"], axis=0).max() < open_gap - 0.08
    apply_frame(model, data, "target", np.full(8, np.nan), False)                     # invalid → 유지
    assert np.allclose(data.xpos[bid], [0.4, 0.05, 0.3])
