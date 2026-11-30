"""Native NERO single-arm checks; optional external model stays out of Git."""

from pathlib import Path

import numpy as np
import pytest

from handdata.apps.teleop import SimScene
from handdata.config import load_config
from handdata.core.geometry import make_T, parse_axes

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "assets/nero/single/nero_single.xml").exists(),
                                reason="official NERO single scene not generated")


def test_nero_single_home_and_gripper():
    cfg = load_config(ROOT / "configs/mono_d415_nero.yaml")
    scene = SimScene(cfg, ["right"], physics=False, show_viewer=False)
    try:
        arm = scene.arms["right"]
        p, R = arm.kin.fk(arm.q)
        assert arm.kin.ndof == 7 and set(scene.arms) == {"right"}
        assert np.all((arm.q > arm.kin.lower) & (arm.q < arm.kin.upper))
        assert np.allclose(p, [.35, 0, .9], atol=.002)
        assert np.allclose(R, np.diag([-1., 1., -1.]), atol=.02)
        assert np.allclose(arm.g_open, [.05, -.05])
        arm.g = 1.
        scene.step()
        assert np.allclose(scene.data.qpos[arm.g_adr], [.05, -.05])
    finally:
        scene.close()


def test_nero_single_overhead_height_motion_and_reanchor():
    cfg = load_config(ROOT / "configs/mono_d415_nero.yaml")
    assert cfg.teleop.pos_scale == 1.0
    scene = SimScene(cfg, ["right"], physics=False, show_viewer=False)
    try:
        arm = scene.arms["right"]
        p0, _ = arm.kin.fk(arm.q)
        T = make_T(np.eye(3), [0, 0, .5])
        axes = parse_axes(cfg.teleop.cam_axes_in_base)
        assert arm.update(0., T, 1., axes, cfg.teleop) == "anchor"
        for k in range(1, 91):
            T[2, 3] = .5 - .1 * min(k / 45., 1.)
            arm.update(k / 30., T, 1., axes, cfg.teleop)
        assert np.allclose(arm.target_raw[0] - p0, [0, 0, .1])
        assert arm.ik.converged
        assert np.allclose(arm.kin.fk(arm.q)[0] - p0, [0, 0, .1], atol=.003)
        q_before = arm.q.copy()
        T[2, 3] = .7
        assert arm.update(5., T, 1., axes, cfg.teleop) == "anchor"
        assert np.allclose(arm.q, q_before, atol=.001)
    finally:
        scene.close()


def test_camera_matched_view_projects_like_rgb_and_places_base_to_right():
    import mujoco
    from scipy.spatial.transform import Rotation
    from handdata.core.camera import Intrinsics

    cfg = load_config(ROOT / "configs/mono_d415_nero.yaml")
    intr = Intrinsics(np.array([[620., 0, 315.], [0, 615., 234.], [0, 0, 1]]),
                      np.zeros(5), 640, 480)
    T = make_T(Rotation.from_euler("x", 25, degrees=True).as_matrix() @ np.diag([-1., 1., -1.]),
               [.05, .1, .6])
    settings = dict(cfg.teleop.camera_view)
    settings.pop("view_mode")
    settings["work_yaw_offset_deg"] = 0.
    scene = SimScene(cfg, ["right"], physics=False, show_viewer=False,
                     camera_view=(T, intr, settings))
    try:
        pose = np.asarray(scene.view_info["T_sim_camera"])
        base = scene.data.xpos[scene.model.body("right_base_link").id]
        optical = pose[:3, :3].T @ (base - pose[:3, 3])
        assert intr.project([optical])[0, 0] > intr.K[0, 2]
        center = pose[:3, 3] + (.75 - pose[2, 3]) / pose[2, 2] * pose[:3, 2]
        assert np.isclose(np.linalg.norm((base - center)[:2]), .2)
        assert np.isclose(base[2], .75)
        reach = scene.arms["right"].kin.fk(scene.arms["right"].q)[0] - base
        reach[2] = 0
        reach /= np.linalg.norm(reach)
        forward = pose[:3, 2].copy()
        forward[2] = 0
        forward /= np.linalg.norm(forward)
        assert np.dot(reach, forward) > .999  # Both camera and arm face forward.
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = scene.model.camera("d415_rgb_view").id
        render_scene = mujoco.MjvScene(scene.model, maxgeom=100)
        mujoco.mjv_updateScene(scene.model, scene.data, mujoco.MjvOption(), None, cam,
                              mujoco.mjtCatBit.mjCAT_ALL, render_scene)
        gl = render_scene.camera[0]
        assert np.allclose(gl.pos, pose[:3, 3], atol=1e-6)
        assert np.allclose(gl.forward, pose[:3, 2], atol=1e-6)
        assert np.allclose(gl.up, -pose[:3, 1], atol=1e-6)
        # Recover pixel projection from MuJoCo's native render frustum.
        fx = gl.frustum_near / (2 * gl.frustum_width) * intr.width
        fy = gl.frustum_near / (gl.frustum_top - gl.frustum_bottom) * intr.height
        cx = intr.width / 2 - gl.frustum_center / (2 * gl.frustum_width) * intr.width
        cy = intr.height / 2 + (gl.frustum_top + gl.frustum_bottom) / 2 / (gl.frustum_top - gl.frustum_bottom) * intr.height
        assert np.allclose([fx, fy, cx, cy], [620, 615, 315, 234], atol=1e-4)
    finally:
        scene.close()


def test_nero_first_person_view_has_right_arm_reaching_forward():
    from scipy.spatial.transform import Rotation
    from handdata.core.camera import Intrinsics
    cfg = load_config(ROOT / "configs/mono_d415_nero.yaml")
    intr = Intrinsics(np.array([[620., 0, 315.], [0, 615., 234.], [0, 0, 1]]), np.zeros(5), 640, 480)
    T = make_T(Rotation.from_euler("x", 25, degrees=True).as_matrix() @ np.diag([-1., 1., -1.]), [.05, .1, .6])
    scene = SimScene(cfg, ["right"], False, show_viewer=False, camera_view=(T, intr, cfg.teleop.camera_view))
    try:
        view = scene.view_info
        front = np.asarray(view["robot_work_forward_sim"])
        assert np.allclose(front, [-1., 0., 0.])
        base = np.asarray(view["robot_base_position_sim_m"])
        reach = scene.arms["right"].kin.fk(scene.arms["right"].q)[0] - base
        assert np.allclose(reach[:2], .35 * front[:2], atol=1e-5)
        cam = np.asarray(view["T_sim_camera"])
        offset = cam[:3, 3] - base
        assert np.dot(offset, front) < 0
        assert np.dot(offset, np.cross([0., 0., 1.], front)) > 0
        look = cam[:3, 2].copy()
        look[2] = 0
        look /= np.linalg.norm(look)
        assert np.allclose(look, front)
        optical = cam[:3, :3].T @ (base - cam[:3, 3])
        uv = intr.project([optical])[0]
        assert intr.K[0, 2] < uv[0] < intr.width
        assert intr.K[1, 2] < uv[1] < intr.height
    finally:
        scene.close()


def test_control_image_right_maps_to_view_right_and_preserves_table_height():
    from scipy.spatial.transform import Rotation
    from handdata.apps.sim_camera_view import view_aligned_control_rotation
    R = Rotation.from_euler("x", 25, degrees=True).as_matrix() @ np.diag([-1., 1., -1.])
    view = np.eye(4)
    view[:3, :3] = np.column_stack([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    mapped = view_aligned_control_rotation(R, {"T_sim_camera": view.tolist()})
    assert np.allclose(mapped @ [.02, 0, 0], [0, -.02, 0])
    camera_up = R.T @ [0, 0, .03]
    assert np.allclose(mapped @ camera_up, [0, 0, .03])
    assert np.allclose(mapped.T @ mapped, np.eye(3))
    assert np.isclose(np.linalg.det(mapped), 1)
