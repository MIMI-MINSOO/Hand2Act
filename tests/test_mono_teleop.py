"""mono teleop: 축 방향, 합성 손 → NERO EE 이동 (카메라·뷰어 없이)."""

from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from handdata.apps.mono_teleop import VIEW_FORWARD, MonoTeleop, QuickTemplate, base_from_camera
from handdata.config import load_config
from handdata.core.geometry import make_T, palm_frame, rot_angle

from .test_mono_palm import CFG_PATH, HAND_MM, INTR, TEMPLATE, make_det, pose

ROOT = Path(__file__).resolve().parents[1]


def cam_down(tilt_deg):
    a = np.radians(tilt_deg)
    return np.array([0.0, np.cos(a), np.sin(a)])


@pytest.mark.parametrize("tilt", [0, 30, 64, 88])
def test_base_axes_for_tilted_camera(tilt):
    """카메라가 아래로 기울어도 앞·왼쪽·위가 맞아야 함."""
    up, horiz = -cam_down(tilt), None
    R = base_from_camera(cam_down(tilt), VIEW_FORWARD["ego"])
    assert np.linalg.det(R) == pytest.approx(1.0) and np.allclose(R @ R.T, np.eye(3))
    assert np.allclose(R @ up, [0, 0, 1])
    assert np.allclose(R @ [1, 0, 0], [0, -1, 0])                        # ego: 화면 오른쪽 = 로봇 오른쪽
    horiz = np.array([0.0, -np.sin(np.radians(tilt)), np.cos(np.radians(tilt))])   # 시선의 수평 성분
    assert np.allclose(R @ horiz, [1, 0, 0])
    F = base_from_camera(cam_down(tilt), VIEW_FORWARD["front"])
    assert np.allclose(F @ up, [0, 0, 1]) and np.allclose(F @ [1, 0, 0], [0, 1, 0])  # front: 화면 오른쪽 = 로봇 왼쪽
    assert np.allclose(F @ horiz, [-1, 0, 0])


def test_forward_direction_must_not_be_vertical():
    with pytest.raises(ValueError):
        base_from_camera([0, 1, 0], [0, 1, 0])


def test_quick_template_scales_to_ruler_length():
    q = QuickTemplate("right", 88.0, n=5)
    out = None
    for _ in range(5):
        out = q.add(make_det(pose(10)))
    assert np.linalg.norm(out.points[2] - out.points[0]) == pytest.approx(88.0)
    assert np.allclose(out.points / 88.0, TEMPLATE.points / np.linalg.norm(TEMPLATE.points[2]), atol=1e-3)


def test_quick_template_rejects_bad_detections():
    q = QuickTemplate("right", 90.0, n=5)
    for _ in range(10):                                                  # 너무 작은 손
        assert q.add(make_det(pose(10, xyz=(0, 0, 2500.0)))) is None
    rng = np.random.default_rng(0)
    for _ in range(10):                                                  # 모양이 매 프레임 다름
        d = make_det(pose(10))
        d.world = d.world + rng.normal(0, 0.02, d.world.shape)
        assert q.add(d) is None
    for _ in range(10):                                                  # 손바닥이 비정상적으로 좁음
        d = make_det(pose(10))
        d.world = d.world * [1, 0.3, 1]
        assert q.add(d) is None
    q.miss()
    out = [q.add(make_det(pose(10))) for _ in range(5)]
    assert out[:4] == [None] * 4 and out[4] is not None


@pytest.mark.skipif(not (ROOT / "assets/nero/nero_dual.xml").exists(), reason="scripts/build_nero_scene.py 필요")
@pytest.mark.parametrize("method", ["iterative", "ippe"])
def test_hand_motion_moves_nero_ee(method):
    """64도 아래를 보는 ego 카메라: 손을 앞 6cm·왼쪽 4cm·위 5cm → EE 도 같은 만큼."""
    from handdata.apps.teleop import ArmTeleop
    sel = "track" if method == "ippe" else "auto"
    cfg = load_config(CFG_PATH, [f"mono.pnp.method={method}", f"mono.pnp.selection={sel}"])
    rcfg = load_config(ROOT / "configs/nero_dual.yaml", ["filter_live.pos_min_cutoff=1000", "filter_live.rot_min_cutoff=1000"])
    model = mujoco.MjModel.from_xml_path(str(rcfg.resolve(rcfg.robot.mjcf)))
    arm = ArmTeleop(rcfg, model, "right", rcfg.arms["right"])
    R_bc = base_from_camera(cam_down(64), VIEW_FORWARD["ego"])
    tele = MonoTeleop(cfg, rcfg, INTR, TEMPLATE, arm, R_bc)
    p0, R0 = arm.kin.fk(arm.q)
    T0, d_base = pose(35), np.array([0.06, 0.04, 0.05])
    dR = Rotation.from_euler("z", 12, degrees=True).as_matrix()           # 로봇 z축 기준 12도
    dR_cam = R_bc.T @ dR @ R_bc
    c0 = T0[:3, :3] @ tele.center + T0[:3, 3]
    n = 60
    for k in range(n + 1):
        s = k / n
        Rk = Rotation.from_rotvec(s * Rotation.from_matrix(dR_cam).as_rotvec()).as_matrix() @ T0[:3, :3]
        c = c0 + s * 1000 * (R_bc.T @ d_base)                              # 손바닥 중심을 옮기고 그 자리에서 회전
        r, st = tele.process(k / 30, make_det(make_T(Rk, c - Rk @ tele.center)))
        assert r.valid and st in ("ok", "anchor")
    p, R = arm.kin.fk(arm.q)
    assert np.allclose(p - p0, d_base, atol=0.004), p - p0
    assert np.degrees(rot_angle(R, dR @ R0)) < 2.5


def test_toggle_method_cycles():
    class Arm:
        def reanchor(self):
            self.done = True

    cfg = load_config(CFG_PATH)
    rcfg = load_config(ROOT / "configs/nero_dual.yaml")
    arm = Arm()
    t = MonoTeleop(cfg, rcfg, INTR, TEMPLATE, arm, np.eye(3))
    assert (t.pipe.pnp.method, t.pipe.pnp.selection) == ("iterative", "auto")   # 기본은 설정 그대로
    t.toggle_method()
    assert (t.pipe.pnp.method, t.pipe.pnp.selection) == ("ippe", "track") and arm.done
    t.toggle_method()
    assert t.pipe.pnp.method == "iterative"
    assert HAND_MM.shape == (21, 3) and palm_frame is not None
