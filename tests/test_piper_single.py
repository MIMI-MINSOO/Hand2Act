"""PiPER 물리 장면: 큐브 파지·쌓기, 시점 정렬, 리셋 (카메라·실로봇 없음)."""

from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from handdata.apps.sim_camera_view import view_aligned_control_rotation
from handdata.apps.teleop import SimScene
from handdata.config import load_config
from handdata.core.camera import Intrinsics
from handdata.core.geometry import make_T

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "assets/piper/piper_dual.xml").exists(), reason="PiPER assets missing")
INTR = Intrinsics(np.array([[620., 0, 315.], [0, 615., 234.], [0, 0, 1]]), np.zeros(5), 640, 480)
T_CC = make_T(Rotation.from_euler("x", 25, degrees=True).as_matrix() @ np.diag([-1., 1., -1.]), [.05, .1, .6])


@pytest.fixture
def scene():
    cfg = load_config(ROOT / "configs/mono_d415_piper.yaml")
    s = SimScene(cfg, ["right"], physics=True, show_viewer=False, camera_view=(T_CC, INTR, cfg.teleop.camera_view))
    yield cfg, s
    s.close()


def drive(s, arm, R, p, g, n=40):
    a = arm.kin.fk(arm.q)[0]
    for k in range(1, n + 1):
        arm.q = arm.solver.solve(arm.q, a + (np.asarray(p) - a) * min(1, k / (n * .8)), R).q
        arm.g = g
        arm.write(s.data, True)
        for _ in range(17):
            mujoco.mj_step(s.model, s.data)


def test_view_keeps_scene_layout_and_aligns_axes(scene):
    cfg, s = scene
    assert np.allclose(s.data.body("right_base_link").xpos, [-.00339, -.23305, .75001], atol=1e-5)
    R = view_aligned_control_rotation(T_CC[:3, :3], s.view_info)
    assert np.allclose(R[:, 0], [0, -1, 0], atol=1e-6)      # 화면 오른쪽 → 로봇 오른쪽(-y)
    assert np.isclose(np.linalg.det(R), 1)


def test_pick_and_stack_then_reset(scene):
    cfg, s = scene
    arm = s.arms["right"]
    R = arm.kin.fk(arm.q)[1]
    c0, c1 = s.data.body("cube0").xpos.copy(), s.data.body("cube1").xpos.copy()
    for p, g, n in ((c0 + [0, 0, .12], 1., 40), (c0, 1., 40), (c0, 0., 40), (c0 + [0, 0, .15], 0., 50)):
        drive(s, arm, R, p, g, n)
    assert s.data.body("cube0").xpos[2] > c0[2] + .12
    for p, g, n in ((c1 + [0, 0, .15], 0., 50), (c1 + [0, 0, .052], 0., 40), (c1 + [0, 0, .052], 1., 30),
                    (c1 + [0, 0, .20], 1., 40)):
        drive(s, arm, R, p, g, n)
    top, bottom = s.data.body("cube0").xpos, s.data.body("cube1").xpos
    assert top[2] - bottom[2] == pytest.approx(.05, abs=.003)
    assert np.linalg.norm(top[:2] - bottom[:2]) < .025
    s.reset()
    assert np.allclose(s.data.body("cube0").xpos, c0, atol=1e-6)
    assert np.allclose(arm.q, arm.home) and arm.anchor is None


def test_table_floor_keeps_fingers_free_and_lifts_immediately(scene):
    from handdata.apps.teleop import _tcp_floor
    cfg, s = scene
    arm = s.arms["right"]
    p0, R = arm.kin.fk(arm.q)
    floor = _tcp_floor(R, cfg.teleop.table_floor)
    T = make_T(np.eye(3), [0, 0, 0])
    arm.update(0., T, 1., np.eye(3), cfg.teleop)
    for k in range(1, 91):                                  # 손을 25 cm 내림 (테이블 아래까지)
        T[2, 3] = -.25 * min(k / 60., 1.)
        arm.update(k / 30., T, 1., np.eye(3), cfg.teleop)
        s.step(1 / 30)
    assert arm.target[0][2] == pytest.approx(floor, abs=1e-6)
    table = s.model.geom("table").id
    touching = [s.model.body(s.model.geom_bodyid[g]).name for c in s.data.contact[:s.data.ncon] if table in c.geom for g in c.geom]
    assert not any(n.startswith("right_gripper") for n in touching)
    for k in range(91, 121):                                # 바닥에서 닫기: 끼이지 않음
        arm.update(k / 30., T, 0., np.eye(3), cfg.teleop)
        s.step(1 / 30)
    assert np.abs(s.data.qpos[arm.g_adr]).sum() < .005
    T[2, 3] += .05                                          # 5 cm 들면 바로 5 cm 올라감 (dead zone 없음)
    for k in range(121, 181):
        arm.update(k / 30., T, 0., np.eye(3), cfg.teleop)
    assert arm.target_raw[0][2] == pytest.approx(floor + .05, abs=1e-6)


def test_grasp_guide_geoms(scene):
    from handdata.apps.teleop import draw_grasp_guide, in_grasp
    cfg, s = scene
    arm, vs = s.arms["right"], mujoco.MjvScene(s.model, 100)
    assert in_grasp(s.model, s.data, arm, s.guide) is None
    draw_grasp_guide(mujoco, s.model, s.data, vs, arm, s.guide)
    assert vs.ngeom == 2
    c = s.data.body("cube0").xpos.copy()
    drive(s, arm, arm.kin.fk(arm.q)[1], c + [0, 0, .1], 1.)
    drive(s, arm, arm.kin.fk(arm.q)[1], c + [0, 0, .005], 1.)
    assert in_grasp(s.model, s.data, arm, s.guide) == "cube0"
