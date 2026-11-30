"""PiPER 양팔 장면: NERO 와 같은 배치·홈 위치, 그리퍼, 물리 유지, 추종, mono teleop."""

from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from handdata.apps.mono_teleop import VIEW_FORWARD, MonoTeleop, base_from_camera
from handdata.apps.teleop import ArmTeleop
from handdata.config import load_config
from handdata.core.geometry import make_T, rot_angle

from .test_mono_palm import CFG_PATH, INTR, TEMPLATE, make_det, pose

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "assets/piper/piper_dual.xml").exists(), reason="scripts/build_arm_scene.py --robot piper")


def load(name, overrides=None):
    cfg = load_config(ROOT / f"configs/{name}_dual.yaml", overrides)
    return cfg, mujoco.MjModel.from_xml_path(str(cfg.resolve(cfg.robot.mjcf)))


def test_same_layout_and_home_position_as_nero():
    (cn, mn), (cp, mp) = load("nero"), load("piper")
    dn, dp = mujoco.MjData(mn), mujoco.MjData(mp)
    for m, d in ((mn, dn), (mp, dp)):
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        mujoco.mj_forward(m, d)
    for s in ("right", "left"):
        assert np.allclose(dn.body(f"{s}_base_link").xpos, dp.body(f"{s}_base_link").xpos, atol=1e-6)
        assert np.allclose(dn.site(f"{s}_tcp").xpos, dp.site(f"{s}_tcp").xpos, atol=0.003)
        R = dp.site(f"{s}_tcp").xmat.reshape(3, 3)
        assert np.degrees(np.arcsin(-R[2, 2])) == pytest.approx(60, abs=1.5) and abs(R[1, 1]) > 0.99
    for n in ("table",):
        assert np.allclose(mn.geom(n).size, mp.geom(n).size) and np.allclose(mn.geom(n).pos, mp.geom(n).pos)
    for n in ("cube0", "cube1", "cube2"):
        assert np.allclose(dn.body(n).xpos, dp.body(n).xpos)
    assert np.allclose(dn.cam("head").xpos, dp.cam("head").xpos)
    assert cp.teleop == cn.teleop and len(cp.arms.right.joints) == 6


def test_gripper_opens_10cm():
    cfg, model = load("piper")
    data, arm, gap = mujoco.MjData(model), ArmTeleop(cfg, model, "right", cfg.arms["right"]), []
    for g in (0.0, 1.0):
        arm.g = g
        arm.write(data, physics=False)
        mujoco.mj_kinematics(model, data)
        gap.append(np.linalg.norm(data.body("right_gripper_link1").xpos - data.body("right_gripper_link2").xpos))
    assert gap[1] - gap[0] == pytest.approx(0.10, abs=0.002)


def test_physics_holds_home_and_tracks():
    cfg, model = load("piper")
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    arms = {s: ArmTeleop(cfg, model, s, cfg.arms[s]) for s in ("right", "left")}
    for _ in range(1000):
        mujoco.mj_step(model, data)
    for a in arms.values():
        assert np.abs(data.qpos[a.kin.qpos_adr] - a.q).max() < 0.02
    arm, err = arms["right"], []
    p0, R0 = arm.kin.fk(arm.q)
    for k in range(60):
        arm.q = arm.solver.solve(arm.q, p0 + [0.05 * np.sin(2 * np.pi * k / 30), 0, 0], R0).q
        arm.write(data, True)
        for _ in range(16):
            mujoco.mj_step(model, data)
        err.append(np.linalg.norm(data.site("right_tcp").xpos - arm.kin.fk(arm.q)[0]))
    print(f"\n  PiPER 물리 추종 오차: mean {np.mean(err) * 1000:.1f} max {np.max(err) * 1000:.1f} mm")
    assert np.mean(err) < 0.012


def test_mono_teleop_moves_piper():
    """64도 아래를 보는 ego 카메라: 손을 앞 5cm·왼쪽 4cm·아래 5cm, 로봇 z축 기준 10도 회전 → PiPER EE 도 같은 만큼."""
    cfg = load_config(CFG_PATH)
    rcfg, model = load("piper", ["filter_live.pos_min_cutoff=1000", "filter_live.rot_min_cutoff=1000"])
    arm = ArmTeleop(rcfg, model, "right", rcfg.arms["right"])
    a = np.radians(64)
    R_bc = base_from_camera([0, np.cos(a), np.sin(a)], VIEW_FORWARD["ego"])
    tele = MonoTeleop(cfg, rcfg, INTR, TEMPLATE, arm, R_bc)
    p0, R0 = arm.kin.fk(arm.q)
    T0, d, dR = pose(35), np.array([0.05, 0.04, -0.05]), Rotation.from_euler("z", 10, degrees=True).as_matrix()
    rv, c0 = Rotation.from_matrix(R_bc.T @ dR @ R_bc).as_rotvec(), T0[:3, :3] @ tele.center + T0[:3, 3]
    for k in range(61):
        s = k / 60
        Rk = Rotation.from_rotvec(s * rv).as_matrix() @ T0[:3, :3]
        tele.process(k / 30, make_det(make_T(Rk, c0 + s * 1000 * (R_bc.T @ d) - Rk @ tele.center)))
    p, R = arm.kin.fk(arm.q)
    assert np.allclose(p - p0, d, atol=0.004), p - p0
    assert np.degrees(rot_angle(R, dR @ R0)) < 2.5
