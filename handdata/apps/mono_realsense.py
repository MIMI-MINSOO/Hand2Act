"""RealSense RGB -> existing monocular PnP -> optional relative MuJoCo teleop.

No board pose, stereo extrinsic, depth or IMU is used. Use mjpython for the visible
MuJoCo viewer on macOS. Outputs stay camera-frame measurements and relative
simulation targets, never measured robot-base poses.

Optional --robot dry|live: the real PiPER follows the simulated IK joints through
robot.piper_real (rate/joint/workspace limits, status watch, slow home/rest moves).
dry never enables or sends; live needs a typed 'yes' and the manual Space start.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from contextlib import ExitStack
import json
import os
from pathlib import Path
import tempfile
import time
import sys

import cv2
import numpy as np

from ..calib.hand_model import model_from_observations
from ..config import add_config_args, load_config
from ..core.geometry import parse_axes, quat_from_R
from ..core.lifting import HandModel, hand_points_in_palm_frame
from ..core.realsense_mono import RealSenseColor, RecordedColor
from ..core.tracker import HandTracker
from ..pipeline import HIGH_REPROJ, NO_HAND, PNP_FAIL, FrameProcessor
from ..robot.palm_fist import GripHold, PalmFistController
from ..robot.piper_real import RobotAbort
from ..viz import draw_frame, put_lines
from .camera_preview import CameraPreview, normalize_key
from .session_report import start_report
from .robot_link import command_robot, robot_fields, start_robots
from .sim_camera_view import view_aligned_control_rotation
from .teleop import SimScene


def _distribution(values):
    return ({"median": float(np.median(values)), "p95": float(np.percentile(values, 95))}
            if values else None)


def load_control_frame(path, serial, intr, *, same_profile=True):
    """same_profile=False: 같은 카메라의 다른 해상도. 카메라 pose 는 해상도와 무관하므로 시리얼만 확인."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (str(data["serial"]) != str(serial) or same_profile and
            (int(data["width"]), int(data["height"])) != (intr.width, intr.height)):
        raise ValueError("control-frame serial/profile does not match the RGB source")
    if same_profile and not np.allclose(np.asarray(data["intrinsics_K"]), intr.K, atol=1e-8, rtol=1e-8):
        raise ValueError("control-frame factory K does not match the active RGB profile")
    T = np.asarray(data["T_control_camera"], float)
    if (T.shape != (4, 4) or not np.isfinite(T).all() or
            not np.allclose(T[3], [0, 0, 0, 1]) or
            not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6) or
            not np.isclose(np.linalg.det(T[:3, :3]), 1., atol=1e-6)):
        raise ValueError("invalid rigid T_control_camera")
    return T


def _write_depth(path, raw):
    if not cv2.imwrite(str(path), raw, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(f"could not save {path}")


def _invoking_owner():
    """Keep new sudo-created session artifacts accessible to the invoking user."""
    if os.name == "posix" and os.geteuid() == 0:
        try:
            uid, gid = int(os.environ["SUDO_UID"]), int(os.environ["SUDO_GID"])
        except (KeyError, ValueError):
            return None
        if uid > 0 and gid >= 0:
            return uid, gid
    return None


class TeleopGate:
    """Visible live control starts only after valid poses and an explicit Space."""

    def __init__(self, manual, hold_sec, ready_frames=15):
        self.manual, self.hold_sec, self.ready_frames = manual, hold_sec, ready_frames
        self.enabled, self.valid_run, self.last_valid = not manual, 0, None

    @property
    def ready(self):
        return self.valid_run >= self.ready_frames

    @property
    def status(self):
        if not self.manual:
            return "RUN: SPACE re-anchor"
        return "RUN: SPACE pause" if self.enabled else ("READY: SPACE start" if self.ready else "WAIT FOR HAND")

    def observe(self, t, valid):
        if self.manual and self.enabled and self.last_valid is not None and t - self.last_valid > self.hold_sec:
            self.enabled, self.valid_run = False, 0
        self.valid_run = self.valid_run + 1 if valid else 0
        if valid:
            self.last_valid = t

    def toggle(self):
        if self.enabled:
            self.enabled = False
        elif self.ready:
            self.enabled = True
        return self.enabled


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_config_args(p)
    p.set_defaults(config="configs/mono_d415_demo.yaml")
    input_group = p.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--serial")
    input_group.add_argument("--replay", help="existing --record session; no camera access")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--startup-timeout-ms", type=int, default=10000)
    p.add_argument("--duration", type=float, default=0., help="seconds; 0 runs until q/Ctrl-C")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--probe-only", action="store_true", help="RGB/factory/timing only; no hand model needed")
    p.add_argument("--wrist-middle", type=float, help="measured wrist to middle MCP length in meters")
    p.add_argument("--hand-model", help="explicit existing hand model instead of online ruler calibration")
    p.add_argument("--method", choices=["pinch", "palm-fist"], default="pinch")
    p.add_argument("--compare-methods", action="store_true", help="record both methods on the same detections")
    p.add_argument("--plane-calib-frames", type=int, default=15)
    p.add_argument("--phase", choices=["free", "open_hold", "move", "rotate", "closed_hold", "cycles"], default="free")
    p.add_argument("--control-frame", help="fixed table-frame JSON; no runtime board estimation")
    p.add_argument("--calib-frames", type=int, default=30)
    p.add_argument("--sim", action="store_true", help="relative kinematic MuJoCo teleop; never a real robot")
    p.add_argument("--physics", action="store_true", help="step MuJoCo contacts/actuators so cubes can be grasped")
    p.add_argument("--auto-start", action="store_true", help="opt into automatic live sim control")
    p.add_argument("--ready-frames", type=int, default=15)
    p.add_argument("--headless", action="store_true", help="disable both OpenCV and MuJoCo windows")
    p.add_argument("--no-camera-preview", action="store_true", help="hide RGB preview but keep simulation viewer")
    p.add_argument("--record", action="store_true", help="save processed input RGB PNGs as well as poses/timing")
    p.add_argument("--record-depth", action="store_true",
                   help="also save raw Z16 depth for offline evaluation; never used for control")
    p.add_argument("--no-report", action="store_true", help="skip the automatic video/z report after recording")
    p.add_argument("--out", default="data/mono_d415")
    p.add_argument("--robot", choices=["dry", "live"],
                   help="real PiPER follows the simulated IK joints (needs --sim). dry: read-only, never "
                        "enables or sends; live: enables and moves the arm after a typed 'yes'")
    p.add_argument("--robot-can", help="CAN interface (default robot_real.can); 'none' = no hardware (dry only)")
    p.add_argument("--robot-ready", choices=["home", "current"],
                   help="home: move the arm to the sim home pose; current: match the sim to the arm's pose")
    p.add_argument("--robot-keep-enabled", action="store_true", help="leave torque on at exit")
    a = p.parse_args(argv)
    # mjpython and OpenCV HighGUI each need their own macOS main GUI thread.
    show_preview = not (a.headless or a.no_camera_preview)
    separate_preview = show_preview and a.sim and sys.platform == "darwin"
    show_camera_window = show_preview and not separate_preview
    pending_keys = []
    if not np.isfinite(a.duration) or a.duration < 0 or min(a.calib_frames, a.ready_frames, a.plane_calib_frames) < 1 or (a.max_frames is not None and a.max_frames < 1):
        p.error("duration must be nonnegative; calibration/max frame counts must be positive")
    if a.wrist_middle is not None and not (np.isfinite(a.wrist_middle) and a.wrist_middle > 0):
        p.error("--wrist-middle must be a positive measured length in meters")
    if not a.probe_only and not a.hand_model and a.wrist_middle is None:
        p.error("provide a measured --wrist-middle or an explicit --hand-model")
    if a.record_depth and (a.replay or not a.record):
        p.error("--record-depth needs a live camera and --record")
    if a.physics and not a.sim:
        p.error("--physics needs --sim")
    if a.robot and not a.sim:
        p.error("--robot needs --sim (the real arm follows the simulated IK joints)")
    if a.robot == "live" and a.replay:
        p.error("--robot live cannot run on a replay; use --robot dry --robot-can none")
    if a.robot == "live" and a.robot_can == "none":
        p.error("--robot-can none is only for --robot dry")
    if a.robot == "live" and (a.headless or a.auto_start):
        p.error("--robot live needs the manual Space start: drop --headless/--auto-start")
    if a.probe_only and a.sim:
        p.error("--probe-only cannot run teleoperation")
    cfg = load_config(a.config, a.set)
    side = cfg.hand.side
    gate = TeleopGate(a.sim and not (a.headless or a.replay or a.auto_start),
                      float(cfg.get("teleop", {}).get("hold_sec", .4)), a.ready_frames)
    if a.sim and side not in cfg.get("arms", {}):
        p.error(f"config has no simulation arm for {side}")
    model = HandModel.load(cfg.resolve(a.hand_model)) if a.hand_model else None
    if model is not None and model.side != side:
        p.error("hand-model side does not match configured hand side")

    root = cfg.resolve(a.out)
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=time.strftime("mono_%Y%m%d_%H%M%S_"), dir=root))
    owner = _invoking_owner()
    if owner is not None:
        os.chown(run, *owner)
    print(f"session: {run}", flush=True)
    if a.record:
        (run / "rgb").mkdir()
    if a.record_depth:
        (run / "depth").mkdir()
    session = {"status": "starting", "serial": str(a.serial),
               "requested_profile": {"width": a.width, "height": a.height, "fps": a.fps},
               "coordinate_frame": "D415 optical camera; relative simulation mapping only",
               "timestamp_note": "host receive time is not exposure time",
               "simulation": a.sim, "raw_rgb_recorded": a.record,
               "hand_tracking_enabled": not a.probe_only,
               "replay_input": str(cfg.resolve(a.replay)) if a.replay else None,
               "control_start": "manual" if gate.manual else "automatic",
               "method": a.method, "compare_methods": a.compare_methods, "physics": a.physics,
               "raw_depth_recorded": a.record_depth,
               "camera_preview": "separate_process" if separate_preview else
                                 ("in_process" if show_camera_window else "disabled"),
               "wrist_middle_measured_m": a.wrist_middle, "config": cfg.to_plain()}
    (run / "session.json").write_text(json.dumps(session, indent=2), encoding="utf-8")
    rows, observations, latencies, host_times, frame_numbers = [], [], [], [], []
    detected = valid_count = sim_updates = ik_converged = side_mismatches = 0
    started = time.monotonic()
    proc = sim = None
    bridge = link = None
    exit_info = {"normal": False}
    palm_controller = None
    grip_hold, previous_t, reset_count = GripHold(), None, 0
    depth_jobs, depth_frames = deque(), 0
    plane_saved = False
    phase = a.phase
    previous_gate_status = None
    try:
        with ExitStack() as stack:
            source = stack.enter_context(RecordedColor(cfg.resolve(a.replay)) if a.replay else
                                         RealSenseColor(a.serial, a.width, a.height, a.fps,
                                                        startup_timeout_ms=a.startup_timeout_ms,
                                                        **({"record_depth": True} if a.record_depth else {})))
            intr = source.intrinsics
            intr.save(run / "intrinsics_color.json")
            session["device"] = source.device_info
            if a.record_depth:
                (run / "depth_info.json").write_text(json.dumps(source.depth_info, indent=2), encoding="utf-8")
                depth_pool = ThreadPoolExecutor(max_workers=2)
                stack.callback(depth_pool.shutdown)
            session["sdk"] = getattr(source, "sdk_info", {})
            if a.replay:
                session["serial"] = source.serial
                session["requested_profile"] = {"width": intr.width, "height": intr.height,
                                                 "fps": intr.meta.get("fps")}
            control_T = (load_control_frame(cfg.resolve(a.control_frame), source.serial, intr)
                         if a.control_frame else np.eye(4))
            if not a.control_frame and a.sim:
                control_T[:3, :3] = parse_axes(cfg.teleop.cam_axes_in_base)
            session["control_frame"] = str(cfg.resolve(a.control_frame)) if a.control_frame else None
            session["T_control_camera"] = control_T.tolist()
            control_R = control_T[:3, :3].copy()
            tracker = None if a.probe_only else stack.enter_context(HandTracker.from_config(cfg))
            if model is not None:
                model.save(run / "hand_model.json")
            if a.sim:
                view_settings = cfg.teleop.get("camera_view", {})
                view_kwargs = {}
                if view_settings.get("enabled") and a.control_frame:
                    view_kwargs["camera_view"] = (control_T, intr, view_settings)
                elif view_settings.get("enabled"):
                    print("camera-matched view requires --control-frame; using free view", flush=True)
                sim = SimScene(cfg, [side], physics=a.physics, show_viewer=not a.headless,
                               key_callback=pending_keys.append, **view_kwargs)
                stack.callback(sim.close)
                session["simulation_view"] = sim.view_info
                if sim.view_info and cfg.teleop.get("align_control_to_view", False):
                    control_R = view_aligned_control_rotation(control_R, sim.view_info)
            session["R_sim_camera_control"] = control_R.tolist()
            if a.robot:
                link = start_robots(a.robot, cfg, sim, {side: a.robot_can}, stack, session, exit_info,
                                    ready=a.robot_ready, keep_enabled=a.robot_keep_enabled)[side]
                bridge = link.bridge
            preview = stack.enter_context(CameraPreview()) if separate_preview else None
            frame_log = stack.enter_context((run / "frames.jsonl").open("x", encoding="utf-8"))
            started = time.monotonic()
            first_host = None
            while a.max_frames is None or len(rows) < a.max_frames:
                if a.duration and time.monotonic() - started >= a.duration:
                    break
                try:
                    packet = source.read()
                except StopIteration:
                    break
                processing_start = time.monotonic_ns() if a.replay else packet.host_received_ns
                if first_host is None:
                    first_host = packet.host_received_ns
                t = (packet.host_received_ns - first_host) / 1e9
                if a.replay and bridge is not None:
                    # 로봇 스레드는 실시간이라 재생도 녹화 시각에 맞춤 (빠르게 돌리면 지연이 부풀려짐)
                    time.sleep(max(0., t - (time.monotonic() - started)))
                host_times.append(packet.host_received_ns)
                frame_numbers.append(packet.frame_number)
                det = None if tracker is None else tracker.detect(packet.image_bgr, t)
                detected += int(det is not None)
                side_mismatches += int(det is not None and not det.side_matched)
                result, ee = None, np.full((4, 4), np.nan)
                ee_a, ee_b = ee.copy(), ee.copy()
                valid_a = valid_b = False
                g_a = g_b = selected_gripper = np.nan
                state, valid = ("probe" if a.probe_only else "calibrating"), False
                if tracker is not None and model is None:
                    if det is not None:
                        observations.append(hand_points_in_palm_frame(det.world, side))
                    if len(observations) >= a.calib_frames:
                        model = model_from_observations(observations, side, "ruler", 0., a.wrist_middle,
                                                        {"source": "mono_realsense"})
                        model.save(run / "hand_model.json")
                        print(f"hand model ready: {len(observations)} views", flush=True)
                elif tracker is not None:
                    if proc is None:
                        proc = FrameProcessor(cfg, intr, model)
                        if a.method == "palm-fist" or a.compare_methods:
                            palm_controller = PalmFistController(
                                cfg.retarget, a.plane_calib_frames, cfg.get("teleop", {}).get("flat_rms_ratio", .06),
                                fist=cfg.get("teleop", {}).get("fist"))      # 카메라 시점별 주먹 판정 기준 (없으면 기본값)
                    result = proc.process(t, det, None)
                    valid_a = (not result.flags & (NO_HAND | PNP_FAIL | HIGH_REPROJ)
                             and np.isfinite(result.T_cam_hand).all())
                    if valid_a:
                        ee_a = proc.retarget.ee_pose(result.T_cam_hand, result.kp3d_cam)
                        g_a = result.gripper
                    if palm_controller is not None:
                        candidate = (palm_controller.update(t, result.T_cam_hand, result.kp3d_cam)
                                     if valid_a else None)
                        if not valid_a:
                            palm_controller.missing()
                        if candidate is not None:
                            valid_b, ee_b, g_b = True, candidate.T_camera_ee, candidate.gripper
                        if palm_controller.T_hand_plane is not None and not plane_saved:
                            palm_controller.save(run / "palm_plane.json")
                            plane_saved = True
                            print("open whole-hand plane reference ready", flush=True)
                    valid = valid_a if a.method == "pinch" else valid_b
                    ee = ee_a if a.method == "pinch" else ee_b
                    selected_gripper = g_a if a.method == "pinch" else g_b
                    state = "pose" if valid else "invalid"
                    valid_count += int(valid)
                if sim is not None:
                    arm = sim.arms[side]
                    was_enabled = gate.enabled
                    gate.observe(t, valid)
                    if was_enabled and not gate.enabled:
                        arm.reanchor()
                    hold = (valid and gate.enabled and a.method == "palm-fist"
                            and cfg.teleop.get("grip_hold", False)
                            and grip_hold.update(t, palm_controller.fist_score, selected_gripper))
                    if not (valid and gate.enabled):
                        grip_hold.reset()
                    if hold:
                        state, arm.g = "grip_hold", float(selected_gripper)
                        arm.reanchor()
                    elif valid and gate.enabled:
                        state = arm.update(t, ee, selected_gripper, control_R, cfg.teleop)
                        sim_updates += int(state in {"ok", "anchor"})
                        ik_converged += int(state in {"ok", "anchor"} and arm.ik.converged)
                    elif valid:
                        state = "ready" if gate.ready else "waiting"
                    if bridge is not None:
                        robot_result = command_robot(link, gate.enabled, state)
                        if robot_result in ("jump", "lag") and gate.manual:
                            gate.enabled = False
                            print(f"robot: target {robot_result} → paused; SPACE to restart from here", flush=True)
                        if bridge.faulted and gate.enabled:
                            gate.enabled = False
                    if gate.manual and gate.status != previous_gate_status:
                        print(gate.status, flush=True)
                        previous_gate_status = gate.status
                    depth_text = f" | cam Z={ee[2, 3]:.3f}m" if valid else ""
                    if valid and a.control_frame:
                        height = (control_T[:3, :3] @ ee[:3, 3] + control_T[:3, 3])[2]
                        depth_text += f" h={height:.3f}m"
                    if bridge is not None:
                        depth_text += f" | ROBOT {bridge.short_status()} [{robot_result}]"
                    sim.set_status(gate.status + depth_text + (" | " + palm_controller.status if palm_controller else ""))
                    if sim.model.nmocap and arm.target is not None:
                        sim.data.mocap_pos[0] = arm.target[0]
                    sim.step(t - previous_t if a.replay and previous_t is not None else None)
                    previous_t = t
                latencies.append((time.monotonic_ns() - processing_start) / 1e6)
                row = {"t": t, "frame_number": packet.frame_number,
                       "sensor_timestamp_ms": packet.sensor_timestamp_ms,
                       "timestamp_domain": packet.timestamp_domain,
                       "host_received_ns": packet.host_received_ns, "state": state,
                       "valid_camera_pose": valid, "T_camera_ee": ee,
                       "ee_pos_control": (control_T[:3, :3] @ ee[:3, 3] + control_T[:3, 3]
                                          if valid else np.full(3, np.nan)),
                       "detected_side": det.side if det is not None else "",
                       "side_matched": det.side_matched if det is not None else False,
                       "ee_quat_camera_xyzw": quat_from_R(ee[:3, :3]) if valid else np.full(4, np.nan),
                       "kp3d_camera": result.kp3d_cam if result is not None else np.full((21, 3), np.nan),
                       "uv": result.uv if result is not None else np.full((21, 2), np.nan),
                       "flags": result.flags if result is not None else -1,
                       "reprojection_px": result.reproj_px if result is not None else np.nan,
                       "gripper": selected_gripper,
                       "method": a.method, "phase": phase,
                       "pinch_valid": valid_a, "palm_fist_valid": valid_b,
                       "T_camera_ee_pinch": ee_a, "T_camera_ee_palm_fist": ee_b,
                       "gripper_pinch": g_a, "gripper_palm_fist": g_b,
                       "fist_score": palm_controller.fist_score if palm_controller else np.nan,
                       "mp_world": det.world if det is not None else np.full((21, 3), np.nan),
                       "mp_uvz": det.uvz if det is not None and det.uvz is not None else np.full((21, 3), np.nan)}
                if sim is not None:
                    arm = sim.arms[side]
                    row.update(sim_q_cmd=arm.q.copy(), sim_qpos=sim.data.qpos.copy(),
                               sim_control_enabled=gate.enabled, sim_reset_count=reset_count,
                               sim_target_pos_raw=arm.target_raw[0].copy() if arm.target_raw else np.full(3, np.nan),
                               sim_target_pos_filtered=arm.target[0].copy() if arm.target else np.full(3, np.nan),
                               sim_ee_pos=arm.kin.fk(arm.q)[0],
                               sim_ik_error_m=arm.ik.pos_err if arm.ik is not None else np.nan,
                               sim_ik_orientation_error_rad=arm.ik.ori_err if arm.ik is not None else np.nan)
                if bridge is not None:
                    row.update(robot_fields({side: link}, suffix=False))
                rows.append(row)
                frame_meta = {k: row[k] for k in ("frame_number", "sensor_timestamp_ms",
                                                  "timestamp_domain", "host_received_ns", "state")}
                frame_meta["metadata"] = packet.metadata
                if a.record:
                    image_path = f"rgb/{len(rows) - 1:06d}.png"
                    if not cv2.imwrite(str(run / image_path), packet.image_bgr):
                        raise OSError(f"could not save {image_path}")
                    frame_meta["image"] = image_path
                if a.record_depth:
                    frame_meta["depth"] = None
                    if packet.depth_raw is not None:
                        depth_path = f"depth/{len(rows) - 1:06d}.png"
                        depth_jobs.append(depth_pool.submit(_write_depth, run / depth_path, packet.depth_raw))
                        frame_meta.update(depth=depth_path, **packet.depth_meta)
                        depth_frames += 1
                    while depth_jobs and (depth_jobs[0].done() or len(depth_jobs) > 30):
                        depth_jobs.popleft().result()     # 쓰기 실패를 바로 알림, 메모리 상한
                frame_log.write(json.dumps(frame_meta) + "\n")
                frame_log.flush()
                key = -1
                if show_camera_window or preview is not None:
                    vis = packet.image_bgr.copy()
                    if result is not None:
                        vis = draw_frame(vis, intr, result, model.palm, hud=False)
                    put_lines(vis, [f"{state} frames={len(rows)} valid={valid_count}",
                                    gate.status + depth_text if sim is not None else
                                    f"model views={len(observations)}/{a.calib_frames}  q: quit",
                                    f"{a.method} phase={phase} | " + (palm_controller.status if palm_controller else "pinch"),
                                    "1 open 2 move 3 rotate 4 fist 5 cycles 0 free  R reset"
                                    + ("  E robot E-STOP" if bridge is not None else "")])
                    if preview is not None:
                        pending_keys.extend(preview.show(vis))
                    else:
                        cv2.imshow("Hand2Act D415 monocular RGB", vis)
                        key = normalize_key(cv2.waitKeyEx(1))
                if pending_keys:
                    key = pending_keys.pop(0)
                if key in (27, 256, ord("q"), ord("Q")):
                    break
                if key in map(ord, "012345"):
                    phase = {"0": "free", "1": "open_hold", "2": "move", "3": "rotate",
                             "4": "closed_hold", "5": "cycles"}[chr(key)]
                    print(f"phase: {phase}", flush=True)
                if key in (ord("e"), ord("E")) and bridge is not None:
                    bridge.estop()
                    gate.enabled = False
                    sim.arms[side].reanchor()
                if key in (ord("r"), ord("R")) and sim is not None:
                    sim.reset()
                    grip_hold.reset()
                    reset_count += 1
                    if gate.manual:
                        gate.enabled = False
                    if bridge is not None and bridge.move_to(np.degrees(sim.arms[side].home),
                                                             bridge.c["gripper_open_mm"]):
                        print("robot: moving to the home pose (slow MOVE J); SPACE after it arrives", flush=True)
                    print("simulation reset (cubes and arm home): SPACE to start", flush=True)
                if key == 32 and sim is not None:
                    if bridge is not None and not bridge.ready and not gate.enabled:
                        print(f"robot not ready ({bridge.mode}{': ' + bridge.fault if bridge.fault else ''}); "
                              "start blocked", flush=True)
                    else:
                        if gate.manual:
                            gate.toggle()
                            print(gate.status, flush=True)
                        sim.arms[side].reanchor()
                if sim is not None and not sim.running:
                    break
            exit_info["normal"] = True      # q·창 닫기·시간 종료 (Ctrl+C·예외는 여기 오지 않음)
        for job in depth_jobs:
            job.result()
        session["status"] = "finished"
    except KeyboardInterrupt:
        session["status"] = "interrupted"
    except RobotAbort as exc:
        session.update(status="robot_aborted", error=str(exc))
        print(f"[robot] 중단: {exc}", flush=True)
    except Exception as exc:
        session.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        elapsed = time.monotonic() - started
        intervals = np.diff(np.asarray(host_times, dtype=np.int64)) / 1e6
        capture_span = (host_times[-1] - host_times[0]) / 1e9 if len(host_times) > 1 else 0.
        session["summary"] = {
            "processed_frames": len(rows), "elapsed_sec": elapsed,
            "processed_fps": len(rows) / max(elapsed, 1e-9),
            "receive_fps": (len(rows) - 1) / capture_span if capture_span > 0 else None,
            "depth_frames": depth_frames, "detected_frames": detected, "valid_camera_pose_frames": valid_count,
            "side_mismatch_frames": side_mismatches,
            "valid_camera_pose_ratio": valid_count / len(rows) if rows else 0.,
            "valid_pose_fps": None if a.replay else valid_count / max(elapsed, 1e-9),
            "pose_frames_per_recorded_second": valid_count / capture_span if a.replay and capture_span > 0 else None,
            "simulation_updates": sim_updates, "simulation_ik_converged": ik_converged,
            "robot": bridge.summary() if bridge is not None else None,
            "method": a.method,
            "pinch_valid_frames": int(sum(r["pinch_valid"] for r in rows)),
            "palm_fist_valid_frames": int(sum(r["palm_fist_valid"] for r in rows)),
            "frame_number_gaps": int(np.maximum(np.diff(frame_numbers) - 1, 0).sum()),
            "host_interval_ms": _distribution(intervals.tolist()),
            "host_interval_jitter_std_ms": float(np.std(intervals)) if len(intervals) else None,
            "host_receive_to_pose_and_sim_ms": _distribution(latencies),
            "latency_semantics": ("replay compute only, excludes decode; not live latency" if a.replay else
                                  "host receive to processing end; exposure/USB delay unknown"),
            "timestamp_domains": sorted({r["timestamp_domain"] for r in rows}),
            "interpretation": ("RGB probe only; hand/IK metrics are not measured" if a.probe_only else
                               "monocular model-based estimate; no independent 3D accuracy or exposure latency")}
        if rows:
            np.savez_compressed(run / "poses.npz", **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
        (run / "session.json").write_text(json.dumps(session, indent=2), encoding="utf-8")
        if owner is not None:
            for path in run.rglob("*"):
                os.chown(path, *owner, follow_symlinks=False)
        if show_camera_window:
            cv2.destroyAllWindows()
        print(json.dumps(session["summary"], indent=2), flush=True)
        if a.record and not a.replay and not a.no_report and not a.probe_only and rows:
            start_report(run, owner)
    return run


if __name__ == "__main__":
    main()
