"""Two-hand association, mirrored model, per-hand control, without a camera."""

import json

from pathlib import Path

import cv2
import numpy as np
import pytest

from handdata.apps import bimanual_realsense as bi
from handdata.config import load_config
from handdata.core.geometry import make_T, rot_angle
from handdata.core.lifting import HandModel, PalmLifter, hand_points_in_palm_frame
from handdata.core.realsense_stereo import CameraFrame
from handdata.core.tracker import HandDetection
from .synthetic import camera, detection, hand_model

ROOT = Path(__file__).resolve().parents[1]
needs_piper = pytest.mark.skipif(not (ROOT / "assets/piper/piper_dual.xml").exists(), reason="PiPER assets missing")



def dot(x, side, score=.9):
    uv = np.tile([x, 240.], (21, 1)) + np.random.default_rng(0).normal(0, 1, (21, 2))
    uv[9] += [0, -90]
    return HandDetection(uv, None, None, side, score, True)


def test_mirrored_model_is_a_valid_left_hand():
    right, left = hand_model(), bi.mirror_model(hand_model())
    assert left.side == "left" and left.wrist_middle == pytest.approx(right.wrist_middle)
    assert np.allclose(hand_points_in_palm_frame(left.all21, "left"), left.all21, atol=1e-9)


def test_association_survives_label_flips_and_single_hand_gaps():
    a = bi.HandAssociator()
    out = a.update(0., [dot(150, "left"), dot(500, "right")])
    assert out["left"].uv[0, 0] < 300 < out["right"].uv[0, 0]
    out = a.update(.03, [dot(505, "left"), dot(155, "right")])            # both labels wrong
    assert out["left"].uv[0, 0] < 300 < out["right"].uv[0, 0]
    out = a.update(.06, [dot(510, "left")])                               # only the right hand, wrong label
    assert set(out) == {"right"}
    out = a.update(.09, [dot(160, "right"), dot(512, "right")])           # same label twice
    assert out["left"].uv[0, 0] < 300 < out["right"].uv[0, 0]
    lone = bi.HandAssociator()
    assert [set(lone.update(k / 30, [dot(150, "left")])) for k in range(5)][3:] == [set(), {"left"}]
    same = bi.HandAssociator().update(0., [dot(150, "right"), dot(500, "right")])
    assert same["left"].uv[0, 0] < same["right"].uv[0, 0]


def test_wrong_start_is_corrected_but_glitches_are_not():
    a = bi.HandAssociator()
    for k in range(5):
        out = a.update(k / 30, [dot(500, "left")])          # right hand mislabeled at entry
    assert set(out) == {"left"}
    fixed = False
    for k in range(5, 60):
        out = a.update(k / 30, [dot(500, "right"), dot(150, "left")])
        fixed |= a.corrected
    assert fixed and out["right"].uv[0, 0] > 300 > out["left"].uv[0, 0]
    for k in range(60, 160):                                # 1 of 3 labels wrong: no swap
        labels = ("left", "right") if k % 3 == 0 else ("right", "left")
        out = a.update(k / 30, [dot(500, labels[0]), dot(150, labels[1])])
        assert not a.corrected and out["right"].uv[0, 0] > 300


def test_duplicate_detection_of_one_hand_is_dropped():
    assert len(bi.drop_duplicates([dot(300, "right", .9), dot(310, "left", .6)])) == 1


def test_flip_vote_escapes_wrong_initial_solution():
    intr, model = camera(640, 480, 600.), hand_model()
    from scipy.spatial.transform import Rotation
    base = np.stack([[0, -1, 0], [1, 0, 0], [0, 0, 1.]], axis=1)
    T = make_T(Rotation.from_euler("x", 35, degrees=True).as_matrix() @ base, [0, .03, .45])
    det = detection(model, intr, T)
    for vote in (False, True):
        lifter = PalmLifter(model, intr, refine_lm=False, max_reproj_px=1e9, flip_err_ratio=1e9, flip_vote=vote)
        lifter.lift(det, 0.)
        sols = cv2.solvePnPGeneric(model.palm, det.uv[[0, 5, 9, 13, 17]], intr.K, intr.dist, flags=cv2.SOLVEPNP_IPPE)
        Rs = [cv2.Rodrigues(r)[0] for r in sols[1]]
        wrong = max(Rs, key=lambda R: rot_angle(R, T[:3, :3]))
        lifter._prev_T, lifter._prev_t = make_T(wrong, [0, .03, .45]), 0.
        for k in range(1, 20):
            out = lifter.lift(det, k / 30)
        wrong_now = rot_angle(out.T_cam_hand[:3, :3], T[:3, :3]) > .3
        assert wrong_now != vote


@needs_piper
def test_two_hands_drive_two_arms_and_losing_one_pauses_only_that_arm(monkeypatch, tmp_path):
    intr = camera(848, 480, 600.)
    models = {"right": hand_model(), "left": bi.mirror_model(hand_model())}
    base = np.stack([[0, -1, 0], [1, 0, 0], [0, 0, 1.]], axis=1)
    from scipy.spatial.transform import Rotation
    base = Rotation.from_euler("x", 20, degrees=True).as_matrix() @ base
    x0 = {"right": .13, "left": -.13}

    class Camera:
        def __init__(self, serial, w, h, fps, **kw):
            self.intrinsics, self.serial, self.device_info, self.i = intr, serial, {}, 0
            intr.meta.update(serial=serial, fps=fps)

        def __enter__(self):
            return self

        def __exit__(self, *e):
            pass

        def read(self):
            self.i += 1
            return CameraFrame(self.serial, np.zeros((480, 848, 3), np.uint8), self.i, self.i * 33.3, "hardware_clock",
                               int(self.i * 1e9 / 30), {})

    class Tracker:
        def __enter__(self):
            self.i = 0
            return self

        def __exit__(self, *e):
            pass

        def detect_all(self, image, t):
            self.i += 1
            out = []
            for s in ("right", "left"):
                if s == "left" and self.i > 90:
                    continue
                move = .04 * np.clip((self.i - 50) / 30, 0, 1) * (1 if s == "right" else -1)
                d = detection(models[s], intr, make_T(base, [x0[s] + move, .03, .5]))
                d.side = s if self.i % 7 else ("left" if s == "right" else "right")     # label glitches
                out.append(d)
            return out

    monkeypatch.setattr(bi, "RealSenseColor", Camera)
    monkeypatch.setattr(bi.HandTracker, "from_config", lambda cfg: Tracker())
    hm, cf = tmp_path / "m.json", tmp_path / "c.json"
    models["right"].save(hm)
    Tcc = make_T(Rotation.from_euler("x", 25, degrees=True).as_matrix() @ np.diag([-1., 1., -1.]), [.05, .1, .6])
    cf.write_text(json.dumps({"serial": "X", "width": 640, "height": 480, "intrinsics_K": np.eye(3).tolist(),
                              "T_control_camera": Tcc.tolist()}))
    run = bi.main(["--config", str(ROOT / "configs/bimanual_d415_piper.yaml"), "--serial", "X", "--hand-model", str(hm),
                   "--control-frame", str(cf), "--headless", "--kinematic", "--max-frames", "130", "--out", str(tmp_path / "o")])
    z = np.load(run / "poses.npz")
    k = np.isfinite(z["target_right"][:, 0]) & np.isfinite(z["target_left"][:, 0])
    first, last = np.flatnonzero(k)[0], 85
    dr = z["target_right"][last] - z["target_right"][first]
    dl = z["target_left"][last] - z["target_left"][first]
    assert dr[1] < -.04 and dl[1] > .04                    # 손 4 cm × scale 1.5 (필터 지연), 화면 오른쪽 = 로봇 -y
    assert dr[1] == pytest.approx(-dl[1], abs=.01)
    assert z["active_right"][-1] and not z["active_left"][-1]
    assert np.allclose(z["q_cmd_left"][-1], z["q_cmd_left"][100])
    s = json.loads((run / "session.json").read_text())
    assert s["status"] == "finished" and s["left_model"] == "mirrored right model"


def test_thumb_pause_only_from_a_straight_hand():
    from handdata.robot.palm_fist import ThumbPause
    p = ThumbPause()
    assert not p.update(0., .1, .6, 1.)
    assert p.update(.1, .1, .2, 1.) and not p.paused              # frozen while confirming
    assert p.update(.35, .1, .2, 1.) and p.paused
    assert p.update(.5, .1, .38, 1.)                              # hysteresis
    assert p.update(.6, .1, .6, 1.) and not p.update(.85, .1, .6, 1.)
    q = ThumbPause()
    for k in range(30):
        assert not q.update(k / 30, .6, .1, 0.)                   # fist hides the thumb: not a pause
    r = ThumbPause()
    r.update(0., .1, .2, 1.)
    assert r.update(.25, .1, .2, 1.) and not r.update(.5, .5, .2, 0.)   # thumb first, then fist = grasp


def test_thumb_lateral_is_side_symmetric_and_reference_needs_no_calibration():
    cfg = load_config(ROOT / "configs/bimanual_d415_piper.yaml")
    from handdata.core.geometry import apply_T
    from handdata.robot.palm_fist import PalmFistController
    vals = []
    for model in (hand_model(), bi.mirror_model(hand_model())):
        c = PalmFistController(cfg.retarget, fist=cfg.teleop.fist)
        c.set_reference(model)
        T = make_T(np.diag([1., -1, -1]), [0, 0, .5])
        assert c.update(0., T, apply_T(T, model.all21)) is not None   # first frame
        vals.append(c.thumb_lateral)
        tucked = model.all21.copy()
        tucked[4] = [.07, .01 * np.sign(-tucked[5, 1]), .02]
        c.update(.1, T, apply_T(T, tucked))
        assert c.thumb_lateral < .1
    assert vals[0] == pytest.approx(vals[1]) and vals[0] > .6


@needs_piper
def test_paused_hand_does_not_move_its_arm_and_resumes_without_jump():
    from handdata.apps.teleop import SimScene
    cfg = load_config(ROOT / "configs/bimanual_d415_piper.yaml")
    s = SimScene(cfg, ["right", "left"], False, show_viewer=False)
    model, intr = hand_model(), camera(848, 480, 600.)
    ch = bi.HandChannel("right", cfg, intr, model, s.arms["right"], 5)
    from scipy.spatial.transform import Rotation
    base = Rotation.from_euler("x", 20, degrees=True).as_matrix() @ np.stack([[0, -1, 0], [1, 0, 0], [0, 0, 1.]], axis=1)
    R = np.array([[0., -1, 0], [-1, 0, 0], [0, 0, -1]])

    def step(k, x, tuck):
        m = HandModel("right", model.palm, model.all21.copy())
        if tuck:
            m.all21[1:5] = [[.02, -.01, .01], [.04, .0, .02], [.055, .01, .02], [.07, .015, .02]]
        return ch.step(k / 30, detection(m, intr, make_T(base, [x, .03, .5])), True, R, False)

    for k in range(20):
        row = step(k, .1, False)
    assert row["state"] == "ok"
    for k in range(20, 40):
        row = step(k, .1, True)
    assert row["state"] == "paused"
    q = ch.arm.q.copy()
    for k in range(40, 70):
        row = step(k, .1 - .003 * (k - 40), True)                 # move 9 cm while paused
    assert row["state"] == "paused" and np.allclose(ch.arm.q, q)
    for k in range(70, 90):
        row = step(k, .01, False)
    assert row["state"] == "ok" and np.allclose(ch.arm.q, q, atol=.02)
    s.close()


@needs_piper
def test_position_is_kept_when_wrist_limit_blocks_orientation_and_rotation_is_rate_limited():
    from handdata.apps.teleop import SimScene
    from handdata.core.geometry import R_from_quat
    from scipy.spatial.transform import Rotation
    cfg = load_config(ROOT / "configs/bimanual_d415_piper.yaml", ["teleop.rot_mode=full"])
    s = SimScene(cfg, ["right"], False, show_viewer=False)
    arm, T, previous = s.arms["right"], make_T(np.eye(3), [0, 0, .5]), None
    p0 = arm.kin.fk(arm.q)[0]
    for k in range(90):                                  # 손목을 45도 이상 아래로: joint5 한계
        T[:3, :3] = Rotation.from_euler("y", 50 * min(k / 45, 1), degrees=True).as_matrix()
        arm.update(k / 30, T, 1., np.eye(3), cfg.teleop)
        if previous is not None:
            assert np.degrees(rot_angle(previous, R_from_quat(arm.target[1]))) <= cfg.teleop.max_rot_speed_deg / 30 + 1e-6
        previous = R_from_quat(arm.target[1])
    assert np.abs(arm.q[4]) > 1.2                        # at the joint5 limit
    assert np.linalg.norm(arm.kin.fk(arm.q)[0] - arm.target[0]) < .015
    assert np.linalg.norm(arm.target[0] - p0) < .03


@needs_piper
def test_yaw_only_ignores_tilt_and_closed_hand_locks_rotation():
    from handdata.apps.teleop import SimScene
    from handdata.core.geometry import R_from_quat
    from scipy.spatial.transform import Rotation
    cfg = load_config(ROOT / "configs/bimanual_d415_piper.yaml")
    assert cfg.teleop.rot_mode == "yaw" and cfg.teleop.rot_lock_closed and not cfg.lifting.flip_vote
    s = SimScene(cfg, ["right"], False, show_viewer=False)
    arm = s.arms["right"]
    R0 = arm.kin.fk(arm.q)[1]

    def settle(R, g, start):
        for k in range(start, start + 90):
            arm.update(k / 30, make_T(R, [0, 0, .5]), g, np.eye(3), cfg.teleop)
        return R_from_quat(arm.target[1])

    arm.update(0., make_T(np.eye(3), [0, 0, .5]), 1., np.eye(3), cfg.teleop)
    yaw = Rotation.from_euler("z", 30, degrees=True).as_matrix()
    tilt = Rotation.from_euler("x", 20, degrees=True).as_matrix()
    assert np.degrees(rot_angle(settle(tilt, 1., 1), R0)) < 1
    assert np.degrees(rot_angle(settle(yaw @ tilt, 1., 91), yaw @ R0)) < 4
    arm.reanchor()                                       # GripHold re-anchors when the fist closes
    arm.update(6.1, make_T(yaw @ tilt, [0, 0, .5]), 0., np.eye(3), cfg.teleop)
    locked = R_from_quat(arm.target[1])
    assert np.degrees(rot_angle(settle(np.eye(3), 0., 184), locked)) < .5


def test_steady_palm_damps_tilt_noise_and_rejects_broken_landmarks():
    from handdata.robot.palm_fist import SteadyPalm
    model, intr, rng = hand_model(), camera(848, 480, 600.), np.random.default_rng(3)
    R = np.stack([[0, -1, 0], [-1, 0, 0], [0, 0, -1.]], axis=1) @ cv2.Rodrigues(np.array([0., .3, 0.]))[0]
    T = make_T(R, [.05, .05, .45])
    truth = T[:3, :3] @ model.palm.mean(0) + T[:3, 3]
    lifter = PalmLifter(model, intr)
    steady = SteadyPalm(model.palm, open_cutoff=1., closed_cutoff=.3, gate=.15, max_reject=3)
    raw, smooth = [], []
    for k in range(150):
        det = detection(model, intr, T, rng, noise_px=1.5)
        out = lifter.lift(det, k / 30)
        S = steady.update(k / 30, out.T_cam_hand, intr.normalized(det.uv[[0, 5, 9, 13, 17]]), 0.)
        assert S is not None
        if k > 30:
            raw.append(out.T_cam_hand[:3, :3] @ model.palm.mean(0) + out.T_cam_hand[:3, 3] - truth)
            smooth.append(S[:3, 3] - truth)
    assert np.std(np.diff(np.array(smooth)[:, 2])) < .7 * np.std(np.diff(np.array(raw)[:, 2]))
    assert np.std(np.array(smooth)[:, 2]) < .8 * np.std(np.array(raw)[:, 2])
    assert np.linalg.norm(np.mean(smooth, axis=0)) < .012                 # constant bias cancels in relative teleop
    bad = intr.normalized(det.uv[[0, 5, 9, 13, 17]]).copy()
    bad[1:] = bad[1:].mean(0) + .02 * rng.normal(size=(4, 2)) + [.1, 0.]   # knuckles collapsed beside the hand
    got = [steady.update(5. + k / 30, T, bad, 0.) is None for k in range(5)]
    assert got == [True, True, True, False, True]                         # never rejects forever


def test_rejected_frame_does_not_move_the_arm(monkeypatch):
    cfg = load_config(ROOT / "configs/bimanual_d415_piper.yaml")
    calls = []

    class Arm:
        q, g, ik, target = np.zeros(6), 1., None, None

        def reanchor(self):
            pass

        def update(self, t, T, g, R, c):
            calls.append(T)
            self.ik = type("I", (), {"converged": True, "pos_err": 0., "ori_err": 0.})()
            return "ok"

    intr, model = camera(848, 480, 600.), hand_model()
    channel = bi.HandChannel("right", cfg, intr, model, Arm(), 1)
    T = make_T(np.stack([[0, -1, 0], [-1, 0, 0], [0, 0, -1.]], axis=1), [0., .05, .45])
    det = detection(model, intr, T)
    assert channel.step(0., det, True, np.eye(3), False)["state"] == "ok"
    monkeypatch.setattr(channel.steady, "update", lambda *a: None)
    row = channel.step(1 / 30, det, True, np.eye(3), False)
    assert row["state"] == "reject" and len(calls) == 1 and np.isnan(row["T_camera_ee_steady"]).all()
