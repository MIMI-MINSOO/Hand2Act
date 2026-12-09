import numpy as np

from handdata.core.geometry import apply_T
from handdata.config import load_config
from handdata.robot.palm_fist import PalmFistController, FistGesture, finger_curls
from tests.synthetic import hand_model, random_pose


def fist(points):
    p = points.copy()
    for m in (5, 9, 13, 17):
        direction = p[m + 1] - p[m]
        direction /= np.linalg.norm(direction)
        p[m + 1] = p[m] + .02 * direction
        p[m + 2] = p[m] + .005 * direction + [0, 0, .02]
        p[m + 3] = p[m] - .015 * direction + [0, 0, .005]
    p[4] = .5 * (p[5] + p[9])
    return p


def test_fist_requires_all_four_fingers_and_dwell_not_pinch():
    opened = hand_model().all21
    assert np.max(finger_curls(opened)) < .1
    closed = fist(opened)
    assert np.min(finger_curls(closed)) > .8
    pinch = opened.copy()
    pinch[4] = pinch[8]
    assert np.max(finger_curls(pinch)) < .1
    g = FistGesture()
    assert g.update(0, finger_curls(pinch)) == 1
    assert g.update(.03, finger_curls(closed)) == 1
    assert g.update(.15, finger_curls(closed)) == 0
    assert g.update(.18, finger_curls(opened)) == 0
    assert g.update(.30, finger_curls(opened)) == 1
    partial = opened.copy()
    partial[5:9] = closed[5:9]
    assert FistGesture().update(0, finger_curls(partial)) == 1


def test_occluded_back_of_hand_fist_closes_but_c_shape_and_pinch_do_not():
    # Curl/thumb-fold levels measured on the recorded D415 back-of-hand session.
    def final(*levels, start_closed=False):
        g = FistGesture()
        g.closed = start_closed
        for t in (0., .05, .11):
            out = g.update(t, np.asarray(levels))
        return out
    assert final(.45, .42, .32, .25, 1.) == 0          # real fist, ring/pinky underestimated
    assert final(.16, .21, .14, .21, 0.) == 1          # C-shape
    assert final(.65, .07, .07, .10, .2) == 1          # pinch
    assert final(.45, .42, .32, .39, 0.) == 1          # extended thumb
    assert final(.30, .28, .20, .25, 0., start_closed=True) == 0   # hysteresis keeps grasp
    assert final(.03, .02, .03, .05, 0., start_closed=True) == 1


def test_open_plane_reference_pose_does_not_follow_curling_fingertips(tmp_path):
    cfg = load_config('configs/mono_d415_piper.yaml')
    model = hand_model()
    T = random_pose(np.random.default_rng(42))
    controller = PalmFistController(cfg.retarget, calibration_frames=3)
    assert controller.update(0, T, apply_T(T, fist(model.all21))) is None
    for k in range(3):
        out = controller.update(.1 + k / 30, T, apply_T(T, model.all21))
    assert out is not None and out.gripper == 1
    reference = out.T_camera_ee.copy()
    thumbs_up = fist(model.all21)
    thumbs_up[4] = model.all21[4]
    controller.update(.2, T, apply_T(T, thumbs_up))
    assert controller.update(.35, T, apply_T(T, thumbs_up)).gripper == 1
    controller.update(.4, T, apply_T(T, fist(model.all21)))
    out = controller.update(.55, T, apply_T(T, fist(model.all21)))
    assert out.gripper == 0
    assert np.allclose(out.T_camera_ee, reference)
    assert np.isclose(np.linalg.det(reference[:3, :3]), 1)
    moved = T.copy()
    moved[:3, 3] += [.02, -.01, -.03]
    out = controller.update(.6, moved, apply_T(moved, fist(model.all21)))
    assert np.allclose(out.T_camera_ee[:3, 3] - reference[:3, 3], [.02, -.01, -.03])
    controller.save(tmp_path / 'plane.json')
    assert (tmp_path / 'plane.json').exists()


def test_full_fist_closes_native_simulation_fingers():
    from handdata.apps.teleop import SimScene
    from handdata.core.geometry import parse_axes
    cfg = load_config('configs/mono_d415_demo.yaml')
    model = hand_model()
    T = random_pose(np.random.default_rng(4))
    controller = PalmFistController(cfg.retarget, calibration_frames=2)
    controller.update(0, T, apply_T(T, model.all21))
    opened = controller.update(.04, T, apply_T(T, model.all21))
    scene = SimScene(cfg, ['right'], False, show_viewer=False)
    try:
        arm = scene.arms['right']
        arm.update(.04, opened.T_camera_ee, opened.gripper, parse_axes(cfg.teleop.cam_axes_in_base), cfg.teleop)
        scene.step()
        assert np.linalg.norm(scene.data.qpos[arm.g_adr]) > .01
        for k in range(1, 61):
            out = controller.update(.04 + k / 30, T, apply_T(T, fist(model.all21)))
            arm.update(.04 + k / 30, out.T_camera_ee, out.gripper, parse_axes(cfg.teleop.cam_axes_in_base), cfg.teleop)
            scene.step()
        assert out.gripper == 0
        assert np.linalg.norm(scene.data.qpos[arm.g_adr]) < 1e-5
    finally:
        scene.close()


def test_grip_hold_covers_transition_and_times_out():
    from handdata.robot.palm_fist import GripHold
    h = GripHold(max_hold_sec=.6, settle_sec=.15)
    assert not h.update(0., .04, 1.)
    assert h.update(.03, .2, 1.) and h.update(.1, .4, 1.)     # 쥐는 중
    assert h.update(.2, .4, 0.) and h.update(.3, .4, 0.)      # 닫힌 직후 안정화
    assert not h.update(.4, .4, 0.)                           # 쥔 채 이동
    assert h.update(.5, .2, 0.) and h.update(.6, .05, 1.)     # 펴는 중 + 안정화
    assert not h.update(.8, .05, 1.)
    h.reset()
    assert h.update(1., .2, 1.) and not h.update(1.7, .2, 1.)  # 반쯤 굽힌 손은 계속 얼리지 않음
