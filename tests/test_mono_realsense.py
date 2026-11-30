"""RGB SDK contract and monocular -> IK -> recording, without camera hardware."""

import json
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from handdata.apps import mono_realsense
from handdata.core.realsense_mono import RealSenseColor
from handdata.core.realsense_stereo import CameraFrame
from handdata.core.geometry import make_T
from handdata.pipeline import NO_BOARD, SIDE_MISMATCH
from .synthetic import camera, detection, hand_model, random_pose


def fake_sdk(monkeypatch, *, distortion="distortion.brown_conrady", coeffs=None):
    state = SimpleNamespace(streams=[], serial=None, stopped=0,
                            image=np.zeros((480, 640, 3), np.uint8))
    intr = SimpleNamespace(width=640, height=480, fx=600., fy=601., ppx=320., ppy=240.,
                           model=distortion, coeffs=coeffs or [0.] * 5)
    video = SimpleNamespace(width=lambda: 640, height=lambda: 480, fps=lambda: 30,
                            get_intrinsics=lambda: intr)
    video.as_video_stream_profile = lambda: video
    device = SimpleNamespace(supports=lambda key: True,
                             get_info=lambda key: "SERIAL" if key == "serial_number" else "fake")
    profile = SimpleNamespace(get_stream=lambda stream: video, get_device=lambda: device)
    color = SimpleNamespace(get_data=lambda: state.image, get_frame_number=lambda: 42,
                            get_timestamp=lambda: 1234.5,
                            get_frame_timestamp_domain=lambda: "timestamp_domain.hardware_clock",
                            supports_frame_metadata=lambda key: True,
                            get_frame_metadata=lambda key: 123)

    class Pipeline:
        def start(self, config):
            return profile

        def stop(self):
            state.stopped += 1

        def wait_for_frames(self, timeout):
            state.timeout = timeout
            return SimpleNamespace(get_color_frame=lambda: color)

    class Config:
        def enable_device(self, serial):
            state.serial = serial

        def enable_stream(self, *args):
            state.streams.append(args)

    fields = ("name", "serial_number", "firmware_version", "usb_type_descriptor")
    sdk = SimpleNamespace(pipeline=Pipeline, config=Config,
                          stream=SimpleNamespace(color="COLOR"), format=SimpleNamespace(bgr8="BGR8"),
                          camera_info=SimpleNamespace(**{f: f for f in fields}),
                          frame_metadata_value=SimpleNamespace(actual_exposure="EXPOSURE"))
    monkeypatch.setitem(sys.modules, "pyrealsense2", sdk)
    return state


def test_serial_color_only_factory_intrinsics_and_timing(monkeypatch):
    sdk = fake_sdk(monkeypatch)
    with RealSenseColor("SERIAL") as source:
        packet = source.read()
        assert sdk.serial == "SERIAL"
        assert sdk.streams == [("COLOR", 640, 480, "BGR8", 30)]
        assert source.intrinsics.meta["source"] == "realsense_factory_color"
        assert source.intrinsics.K[1, 1] == 601
        assert np.isnan(source.intrinsics.rms)
        assert packet.frame_number == 42 and packet.sensor_timestamp_ms == 1234.5
        assert packet.timestamp_domain == "timestamp_domain.hardware_clock"
        assert packet.host_received_ns > 0 and packet.metadata == {"actual_exposure": 123}
        assert sdk.timeout == 10000
        source.read()
        assert sdk.timeout == 2000
        sdk.image[:] = 255
        assert not packet.image_bgr.any()  # SDK buffer lifetime cannot mutate a saved observation.
    assert sdk.stopped == 1


def test_unsupported_distortion_stops_stream(monkeypatch):
    sdk = fake_sdk(monkeypatch, distortion="distortion.inverse_brown_conrady", coeffs=[.1, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="unsupported RealSense distortion"):
        with RealSenseColor("SERIAL"):
            pytest.fail("unsupported calibration must not reach hand processing")
    assert sdk.stopped == 1


def fake_camera_and_tracker(monkeypatch, *, no_hand=False, mismatched=False):
    intr, model = camera(640, 480, 600.), hand_model()
    pose = random_pose(np.random.default_rng(11))

    class Camera:
        def __init__(self, serial, width, height, fps, **kwargs):
            self.intrinsics, self.serial = intr, serial
            intr.meta.update(serial=serial, fps=fps)
            self.device_info = {"name": "fake D415", "serial_number": serial}
            self.index = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def read(self):
            self.index += 1
            return CameraFrame(self.serial, np.zeros((480, 640, 3), np.uint8), self.index,
                               self.index * 1000 / 30, "hardware_clock", time.monotonic_ns(),
                               {"actual_exposure": 5000})

    class Tracker:
        def __enter__(self):
            self.index = 0
            return self

        def __exit__(self, *exc):
            pass

        def detect(self, image, t):
            self.index += 1
            if no_hand or self.index in {9, 10}:
                return None
            moved = pose.copy()
            moved[:3, 3] += np.array([0., -.0003, -.0002]) * self.index
            result = detection(model, intr, moved)
            if mismatched:
                result.side, result.side_matched = "left", False
            return result

    monkeypatch.setattr(mono_realsense, "RealSenseColor", Camera)
    monkeypatch.setattr(mono_realsense.HandTracker, "from_config", lambda cfg: Tracker())
    return model


@pytest.mark.parametrize("mismatched", [False, True])
def test_online_model_camera_pose_ik_and_recording(monkeypatch, tmp_path, mismatched):
    model = fake_camera_and_tracker(monkeypatch, mismatched=mismatched)
    run = mono_realsense.main(["--serial", "FAKE_D415", "--headless", "--sim", "--record",
                              "--calib-frames", "3", "--max-frames", "14",
                              "--wrist-middle", str(model.wrist_middle), "--out", str(tmp_path)])
    session = json.loads((run / "session.json").read_text())
    assert session["status"] == "finished"
    summary = session["summary"]
    assert summary["processed_frames"] == 14
    assert summary["valid_camera_pose_frames"] == 9
    assert summary["simulation_updates"] == 9
    assert summary["simulation_ik_converged"] > 0
    assert summary["frame_number_gaps"] == 0
    assert summary["side_mismatch_frames"] == (12 if mismatched else 0)
    assert (run / "hand_model.json").exists() and (run / "intrinsics_color.json").exists()
    metadata = [json.loads(line) for line in (run / "frames.jsonl").read_text().splitlines()]
    assert len(metadata) == 14 and len(list((run / "rgb").glob("*.png"))) == 14
    assert all(m["metadata"]["actual_exposure"] == 5000 for m in metadata)
    with np.load(run / "poses.npz", allow_pickle=False) as z:
        valid = z["valid_camera_pose"]
        assert np.isfinite(z["T_camera_ee"][valid]).all()
        expected_flags = NO_BOARD | (SIDE_MISMATCH if mismatched else 0)
        assert np.all(z["flags"][valid] == expected_flags)
        assert z["kp3d_camera"].shape == (14, 21, 3)
        assert np.array_equal(z["sim_q_cmd"][8], z["sim_q_cmd"][7])  # loss holds simulation.
        assert np.array_equal(z["sim_q_cmd"][9], z["sim_q_cmd"][8])
        import mujoco
        mjmodel = mujoco.MjModel.from_xml_path("assets/demo_arm.xml")
        limits = np.array([mjmodel.joint(f"j{i}").range for i in range(1, 7)])
        assert np.all(z["sim_q_cmd"] >= limits[:, 0])
        assert np.all(z["sim_q_cmd"] <= limits[:, 1])


def test_recorded_replay_preserves_input_timestamps_and_simulation(monkeypatch, tmp_path):
    import hashlib
    model = fake_camera_and_tracker(monkeypatch)
    shared = ["--headless", "--sim", "--calib-frames", "3", "--max-frames", "14",
              "--wrist-middle", str(model.wrist_middle), "--out", str(tmp_path)]
    original = mono_realsense.main(["--serial", "FAKE_D415", "--record", *shared])
    before = hashlib.sha256((original / "frames.jsonl").read_bytes()).hexdigest()
    monkeypatch.setattr(mono_realsense, "RealSenseColor",
                        lambda *args, **kwargs: pytest.fail("replay must not open a camera"))
    replay = mono_realsense.main(["--replay", str(original), *shared])
    assert replay != original
    assert hashlib.sha256((original / "frames.jsonl").read_bytes()).hexdigest() == before
    with np.load(original / "poses.npz", allow_pickle=False) as a, np.load(replay / "poses.npz", allow_pickle=False) as b:
        assert np.array_equal(a["host_received_ns"], b["host_received_ns"])
        assert np.array_equal(a["sensor_timestamp_ms"], b["sensor_timestamp_ms"])
        assert np.allclose(a["T_camera_ee"], b["T_camera_ee"], equal_nan=True)
        assert np.allclose(a["sim_q_cmd"], b["sim_q_cmd"])
    summary = json.loads((replay / "session.json").read_text())["summary"]
    assert summary["valid_pose_fps"] is None
    assert "not live latency" in summary["latency_semantics"]


@pytest.mark.parametrize("hide_preview", [False, True])
def test_mac_sim_uses_viewer_keys_without_opencv_gui(monkeypatch, tmp_path, hide_preview):
    model = fake_camera_and_tracker(monkeypatch)
    monkeypatch.setattr(mono_realsense.sys, "platform", "darwin")
    for name in ("imshow", "waitKey", "destroyAllWindows"):
        monkeypatch.setattr(mono_realsense.cv2, name,
                            lambda *args: pytest.fail("mjpython must not invoke OpenCV GUI on macOS"))
    real_scene = mono_realsense.SimScene

    def scene(cfg, sides, physics, *, show_viewer, key_callback):
        assert show_viewer
        key_callback(ord("Q"))
        return real_scene(cfg, sides, physics, show_viewer=False)

    monkeypatch.setattr(mono_realsense, "SimScene", scene)
    shown = []

    class Preview:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def show(self, frame):
            shown.append(frame.copy())
            return []

    monkeypatch.setattr(mono_realsense, "CameraPreview", Preview)
    saved_model = tmp_path / "known_hand.json"
    model.save(saved_model)
    run = mono_realsense.main(["--serial", "FAKE_D415", "--sim", "--max-frames", "5",
                              "--hand-model", str(saved_model), "--out", str(tmp_path),
                              *(["--no-camera-preview"] if hide_preview else [])])
    report = json.loads((run / "session.json").read_text())
    assert report["status"] == "finished" and report["summary"]["processed_frames"] == 1
    assert report["summary"]["valid_camera_pose_frames"] == 1
    assert report["summary"]["simulation_updates"] == 0 and report["control_start"] == "manual"
    assert report["camera_preview"] == ("disabled" if hide_preview else "separate_process")
    assert len(shown) == (0 if hide_preview else 1)


def test_probe_never_opens_tracker_and_run_directories_are_unique(monkeypatch, tmp_path):
    fake_camera_and_tracker(monkeypatch)
    monkeypatch.setattr(mono_realsense.HandTracker, "from_config",
                        lambda cfg: pytest.fail("RGB probe must not require a MediaPipe model"))
    args = ["--serial", "FAKE_D415", "--probe-only", "--headless", "--max-frames", "2", "--out", str(tmp_path)]
    run0, run1 = mono_realsense.main(args), mono_realsense.main(args)
    assert run0 != run1
    assert json.loads((run0 / "session.json").read_text())["summary"]["valid_camera_pose_frames"] == 0


def test_requires_measured_scale_before_camera_access():
    with pytest.raises(SystemExit) as exc:
        mono_realsense.main(["--serial", "SERIAL", "--headless"])
    assert exc.value.code == 2


def test_demo_simulation_reanchors_after_tracking_timeout():
    from handdata.apps.teleop import SimScene
    from handdata.config import load_config
    from handdata.core.geometry import parse_axes
    cfg = load_config("configs/mono_d415_demo.yaml")
    sim = SimScene(cfg, ["right"], physics=False, show_viewer=False)
    try:
        arm = sim.arms["right"]
        axes = parse_axes(cfg.teleop.cam_axes_in_base)
        hand = make_T(np.diag([1., -1., -1.]), [0., 0., .5])
        assert arm.update(0., hand, .5, axes, cfg.teleop) == "anchor"
        q = arm.q.copy()
        hand[:3, 3] += [.2, .1, .1]
        assert arm.update(1., hand, .5, axes, cfg.teleop) == "anchor"
        assert np.max(np.abs(arm.q - q)) < .001
        sim.step()
        assert np.isfinite(sim.data.qpos).all()
    finally:
        sim.close()


def test_manual_gate_requires_ready_hand_and_disarms_after_loss():
    gate = mono_realsense.TeleopGate(manual=True, hold_sec=.4, ready_frames=3)
    gate.observe(0., True)
    assert not gate.toggle()
    gate.observe(.03, True)
    gate.observe(.06, True)
    assert gate.ready and not gate.enabled
    assert gate.toggle()
    gate.observe(.2, False)
    assert gate.enabled
    gate.observe(.5, False)
    assert not gate.enabled and not gate.ready
    gate.observe(.6, True)
    assert not gate.toggle()
    gate.observe(.63, True)
    gate.observe(.66, True)
    assert gate.toggle()
    assert not gate.toggle()  # explicit pause


def test_overhead_depth_maps_to_height_through_one_euro():
    import mujoco
    from handdata.apps.teleop import ArmTeleop
    from handdata.config import load_config
    from handdata.core.geometry import parse_axes
    cfg = load_config("configs/mono_d415_demo.yaml")
    model = mujoco.MjModel.from_xml_path("assets/demo_arm.xml")
    arm = ArmTeleop(cfg, model, "right", cfg.arms.right)
    R = parse_axes(cfg.teleop.cam_axes_in_base)
    hand = make_T(np.diag([1., -1., -1.]), [0., 0., .5])
    arm.update(0., hand, .5, R, cfg.teleop)
    initial = arm.target[0].copy()
    hand[2, 3] -= .05
    arm.update(1 / 30, hand, .5, R, cfg.teleop)
    assert np.allclose(arm.target_raw[0] - initial, [0., 0., .025])
    assert 0 < arm.target[0][2] - initial[2] < .025  # first filtered sample lags the step.
    for i in range(2, 40):
        arm.update(i / 30, hand, .5, R, cfg.teleop)
    assert arm.target[0][2] - initial[2] > .024
    assert arm.kin.fk(arm.q)[0][2] - initial[2] > .020


def test_control_frame_validates_profile_and_corrects_camera_tilt(tmp_path):
    from scipy.spatial.transform import Rotation
    intr = camera(640, 480, 600.)
    R_camera_board = Rotation.from_euler("x", -26, degrees=True).as_matrix()
    T = np.eye(4)
    T[:3, :3] = np.diag([1., -1., -1.]) @ R_camera_board.T
    data = {"serial": "SERIAL", "width": 640, "height": 480,
            "intrinsics_K": intr.K.tolist(), "T_control_camera": T.tolist()}
    path = tmp_path / "control.json"
    path.write_text(json.dumps(data))
    loaded = mono_realsense.load_control_frame(path, "SERIAL", intr)
    upward_camera_motion = -.05 * R_camera_board[:, 2]
    assert np.allclose(loaded[:3, :3] @ upward_camera_motion, [0, 0, .05])
    with pytest.raises(ValueError, match="serial/profile"):
        mono_realsense.load_control_frame(path, "OTHER_CAMERA", intr)
    data["T_control_camera"][0][0] *= -1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="invalid rigid"):
        mono_realsense.load_control_frame(path, "SERIAL", intr)


def test_status_label_uses_native_scene_without_opencv():
    import mujoco
    from contextlib import nullcontext
    from handdata.apps.teleop import SimScene
    from handdata.config import load_config
    sim = SimScene(load_config("configs/mono_d415_demo.yaml"), ["right"], False, show_viewer=False)
    scene = mujoco.MjvScene(sim.model, 1)
    sim.viewer = SimpleNamespace(user_scn=scene, lock=nullcontext)
    sim.set_status("READY: SPACE start")
    assert scene.ngeom == 1 and scene.geoms[0].label == "READY: SPACE start"
    sim.viewer = None
    sim.close()


def test_camera_failure_leaves_diagnostic_session(monkeypatch, tmp_path):
    class Camera:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            raise RuntimeError("failed to set power state")

        def __exit__(self, *exc):
            pass

    monkeypatch.setattr(mono_realsense, "RealSenseColor", Camera)
    with pytest.raises(RuntimeError, match="power state"):
        mono_realsense.main(["--serial", "SERIAL", "--probe-only", "--headless", "--out", str(tmp_path)])
    session = json.loads(next(tmp_path.glob("mono_*/session.json")).read_text())
    assert session["status"] == "error" and session["summary"]["processed_frames"] == 0


def test_palm_fist_records_paired_methods_and_comparison(monkeypatch, tmp_path):
    from handdata.apps.compare_mono_methods import compare_session
    model = fake_camera_and_tracker(monkeypatch)
    saved = tmp_path / "hand.json"
    model.save(saved)
    run = mono_realsense.main(["--serial", "FAKE_D415", "--headless", "--sim",
                              "--hand-model", str(saved), "--max-frames", "40",
                              "--method", "palm-fist", "--compare-methods", "--plane-calib-frames", "3",
                              "--phase", "open_hold", "--out", str(tmp_path)])
    data = np.load(run / "poses.npz")
    assert (run / "palm_plane.json").exists()
    assert data["pinch_valid"].sum() > data["palm_fist_valid"].sum() > 20
    assert np.all(data["gripper_palm_fist"][data["palm_fist_valid"]] == 1.)
    assert data["mp_world"].shape == (40, 21, 3)
    report = compare_session(run)
    assert report["winner"] is None
    assert report["methods"]["palm_fist"]["labeled_holds"]["open_hold"]["gripper_label_agreement"] == 1.
    assert report["methods"]["palm_fist"]["ik"]["updates"] > 0


def test_nero_input_right_changes_view_right_target_not_forward(monkeypatch, tmp_path):
    from handdata.config import load_config
    model = fake_camera_and_tracker(monkeypatch)
    intr = camera(640, 480, 600.)
    pose = random_pose(np.random.default_rng(11))

    class Tracker:
        def __enter__(self):
            self.index = 0
            return self

        def __exit__(self, *_):
            pass

        def detect(self, image, t):
            self.index += 1
            T = pose.copy()
            T[0, 3] += .0005 * self.index
            return detection(model, intr, T)

    monkeypatch.setattr(mono_realsense.HandTracker, "from_config", lambda cfg: Tracker())
    saved = tmp_path / "hand.json"
    model.save(saved)
    # Same nominal D415/table axis orientation as the first-person scene.
    from scipy.spatial.transform import Rotation
    T = make_T(Rotation.from_euler("x", 25, degrees=True).as_matrix() @ np.diag([-1., 1., -1.]), [.05, .1, .6])
    frame = tmp_path / "control.json"
    frame.write_text(json.dumps({"serial": "FAKE_D415", "width": 640, "height": 480,
                                 "intrinsics_K": intr.K.tolist(), "T_control_camera": T.tolist()}))
    cfg = load_config('configs/mono_d415_nero.yaml')
    if not cfg.resolve(cfg.robot.mjcf).exists():
        pytest.skip('optional NERO scene absent')
    run = mono_realsense.main(["--serial", "FAKE_D415", "--headless", "--sim", "--max-frames", "20",
                              "--config", "configs/mono_d415_nero.yaml", "--control-frame", str(frame),
                              "--hand-model", str(saved), "--out", str(tmp_path)])
    session = json.loads((run / 'session.json').read_text())
    data = np.load(run / 'poses.npz')
    view = np.array(session['simulation_view']['T_sim_camera'])
    delta = data['sim_target_pos_raw'][-1] - data['sim_target_pos_raw'][0]
    assert delta @ view[:3, 0] > .004
    assert abs(delta @ np.array(session['simulation_view']['robot_work_forward_sim'])) < 1e-4


def test_optional_raw_depth_keeps_geometry_and_color_path(monkeypatch):
    sdk = fake_sdk(monkeypatch)
    rs = sys.modules["pyrealsense2"]
    rs.stream.depth, rs.format.z16 = "DEPTH", "Z16"
    raw = np.arange(480 * 640, dtype=np.uint16).reshape(480, 640)
    Rcol = [0., 1., 0., -1., 0., 0., 0., 0., 1.]               # column-major
    dintr = SimpleNamespace(width=640, height=480, fx=380., fy=381., ppx=321., ppy=239.,
                            model="distortion.brown_conrady", coeffs=[0.] * 5)
    dprof = SimpleNamespace(get_intrinsics=lambda: dintr, fps=lambda: 30,
                            get_extrinsics_to=lambda v: SimpleNamespace(rotation=Rcol, translation=[.015, 0., 0.]))
    dprof.as_video_stream_profile = lambda: dprof
    base = rs.pipeline

    class Pipeline(base):
        def start(self, config):
            profile = super().start(config)
            color = profile.get_stream("COLOR")
            profile.get_stream = lambda s: dprof if s == "DEPTH" else color
            profile.get_device().first_depth_sensor = lambda: SimpleNamespace(get_depth_scale=lambda: .001)
            return profile

        def wait_for_frames(self, timeout):
            frames = super().wait_for_frames(timeout)
            frames.get_depth_frame = lambda: SimpleNamespace(
                get_data=lambda: raw, get_frame_number=lambda: 7, get_timestamp=lambda: 1230.,
                get_frame_timestamp_domain=lambda: "timestamp_domain.hardware_clock")
            return frames

    rs.pipeline = Pipeline
    with RealSenseColor("SERIAL", record_depth=True) as source:
        packet = source.read()
        assert sdk.streams[1] == ("DEPTH", 640, 480, "Z16", 30)
        info = source.depth_info
        assert np.allclose(np.array(info["T_color_depth"])[:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        assert info["depth_scale_m"] == .001 and info["K"][0][0] == 380.
        assert packet.depth_raw.dtype == np.uint16 and np.array_equal(packet.depth_raw, raw)
        assert packet.depth_meta["depth_frame_number"] == 7 and packet.frame_number == 42
