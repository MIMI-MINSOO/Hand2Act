"""One RealSense RGB camera, two hands -> two simulated PiPER arms (palm-fist method).

Each hand has its own association, PnP, palm reference, fist gripper and arm anchor.
Per-hand pause without a keyboard: straight fingers with the thumb tucked under the
palm stop that arm; showing the thumb resumes it from where it stopped.
Depth, if recorded, is saved for evaluation and never used here.
Keys: Space start/pause, R reset, [ ] position scale, , . rotation scale, Y yaw-only/full, Q quit.

Optional --robot dry|live: real PiPER arms follow the simulated IK joints (apps.robot_link,
robot.piper_real; right = can_slave, left = can_master by default, E = controller e-stop).
Without --control-frame the camera->robot axes come from teleop.cam_axes_in_base and the
free viewer is used (no table frame, no z report).
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np

from ..config import add_config_args, load_config
from ..core.geometry import make_T, parse_axes
from ..core.landmarks import PALM
from ..core.lifting import HandModel
from ..core.realsense_mono import RealSenseColor, RecordedColor
from ..core.tracker import HandTracker
from ..pipeline import HIGH_REPROJ, NO_HAND, PNP_FAIL, FrameProcessor
from ..robot.palm_fist import GripHold, PalmFistController, SteadyPalm, ThumbPause, thumb_out_2d
from ..robot.piper_real import RobotAbort
from ..viz import draw_frame, put_lines
from .camera_preview import CameraPreview, normalize_key
from .mono_realsense import _distribution, _invoking_owner, _write_depth, load_control_frame
from .robot_link import (all_ready, any_faulted, command_robot, command_robots, pair_guard, robot_fields,
                         start_robots)
from .session_report import start_report
from .sim_camera_view import view_aligned_control_rotation
from .teleop import SimScene, in_grasp

SIDES = ("right", "left")
NAN4 = np.full((4, 4), np.nan)


def mirror_model(model: HandModel) -> HandModel:
    """Opposite hand with the same size. Palm frame: x fingers, z palm side, y flips."""
    flip = np.array([1., -1., 1.])
    return HandModel(side="left" if model.side == "right" else "right", palm=model.palm * flip,
                     all21=model.all21 * flip, method=model.method, h_offset=model.h_offset,
                     n_frames=model.n_frames, std_mm=list(model.std_mm),
                     meta={**model.meta, "mirrored_from": model.side})


def drop_duplicates(dets):
    """MediaPipe can report one hand twice: keep the higher score when palms coincide."""
    out = []
    for d in sorted(dets, key=lambda d: -d.score):
        size = np.linalg.norm(d.uv[9] - d.uv[0])
        if all(np.linalg.norm(d.uv[PALM].mean(0) - o.uv[PALM].mean(0)) > .5 * size for o in out):
            out.append(d)
    return out[:2]


class HandAssociator:
    """Keep left/right by palm position, immune to single label glitches.

    A lone new hand needs `start` equal labels in a row. A track whose label keeps
    disagreeing for `fix` frames is corrected, so a wrong start cannot persist.
    """

    def __init__(self, hold_sec=.4, max_px=160., start=5, fix=12):
        self.hold_sec, self.max_px, self.last = hold_sec, max_px, {}
        self.start, self.fix = start, fix
        self.wrong = {s: 0 for s in SIDES}
        self.lone = (None, 0)
        self.corrected = False           # this frame: caller must restart both channels

    def update(self, t, dets):
        dets, self.corrected = drop_duplicates(dets), False
        center = [d.uv[PALM].mean(0) for d in dets]
        recent = [s for s in SIDES if s in self.last and t - self.last[s][1] <= self.hold_sec]
        pairs = sorted((np.linalg.norm(center[i] - self.last[s][0]), i, s)
                       for i in range(len(dets)) for s in recent)
        out, used = {}, set()
        if len(dets) == 2 and len(recent) == 2:            # jointly cheapest pairing
            cost = {(i, s): np.linalg.norm(center[i] - self.last[s][0]) for i in (0, 1) for s in SIDES}
            keep = cost[0, "right"] + cost[1, "left"] <= cost[0, "left"] + cost[1, "right"]
            pairs = [(cost[i, s], i, s) for i, s in (((0, "right"), (1, "left")) if keep else ((0, "left"), (1, "right")))]
        for d, i, s in pairs:
            if d <= self.max_px and i not in used and s not in out:
                out[s] = dets[i]
                used.add(i)
        lone = None
        rest = [i for i in range(len(dets)) if i not in used]
        free = [s for s in SIDES if s not in out]
        if len(rest) == 2 and len(free) == 2:
            a, b = rest
            if dets[a].side != dets[b].side:
                out[dets[a].side], out[dets[b].side] = dets[a], dets[b]
            else:                                          # overhead, operator behind: right hand on the right
                a, b = sorted(rest, key=lambda i: center[i][0])
                out["left"], out["right"] = dets[a], dets[b]
        elif len(rest) == 1 and len(free) == 1:            # other hand already tracked
            out[free[0]] = dets[rest[0]]
        elif len(rest) == 1 and len(free) == 2:
            lone = dets[rest[0]].side
            self.lone = (lone, self.lone[1] + 1 if self.lone[0] == lone else 1)
            if self.lone[1] >= self.start:
                out[lone] = dets[rest[0]]
        if lone is None:
            self.lone = (None, 0)
        out = self._correct(out)
        for s, d in out.items():
            self.last[s] = (d.uv[PALM].mean(0), t)
        return out

    def _correct(self, out):
        for s in SIDES:                                    # leaky counter: labels flicker
            if s in out:
                self.wrong[s] = self.wrong[s] + 1 if out[s].side != s else max(self.wrong[s] - 2, 0)
        both = len(out) == 2
        if both and all(self.wrong[s] >= self.fix // 2 for s in SIDES) and sum(self.wrong.values()) >= 2 * self.fix:
            out = {"right": out["left"], "left": out["right"]}
        elif len(out) == 1 and self.wrong[next(iter(out))] >= self.fix:
            s, d = next(iter(out.items()))
            out = {"left" if s == "right" else "right": d}
        else:
            return out
        self.wrong, self.last, self.corrected = {s: 0 for s in SIDES}, {}, True
        return out


def palms_overlap(a, b):
    """Palm boxes (wrist + MCPs) intersect: 2D landmarks are unreliable then."""
    lo = np.maximum(a.uv[PALM].min(0), b.uv[PALM].min(0))
    hi = np.minimum(a.uv[PALM].max(0), b.uv[PALM].max(0))
    return bool(np.all(hi > lo))


def palm_at_edge(uv, size, margin=12):
    """A palm landmark near/outside the image border: the hand is leaving the view."""
    q = uv[PALM]
    return bool(np.any(q < margin) or np.any(q > np.asarray(size) - margin))


class HandChannel:
    """Everything that belongs to one hand and its arm."""

    def __init__(self, side, cfg, intr, model, arm, ready_frames):
        self.side, self.cfg, self.arm, self.model = side, cfg, arm, model
        self.proc = FrameProcessor(cfg, intr, model)
        self.palm = PalmFistController(cfg.retarget, fist=cfg.teleop.get("fist"))
        self.palm.set_reference(model)                     # no open-hand calibration wait
        thumb = dict(cfg.teleop.get("thumb_pause") or {})
        self.thumb_enabled = bool(thumb.pop("enabled", True))      # false: 엄지 숨김 정지를 쓰지 않음
        self.thumb_measure = str(thumb.pop("measure", "lateral"))  # lateral: 3D thumb_lateral, image: thumb_out_2d
        if self.thumb_measure not in ("lateral", "image"):
            raise ValueError(f"teleop.thumb_pause.measure must be lateral or image, got {self.thumb_measure!r}")
        self.thumb = ThumbPause(**thumb)
        self.thumb_value = np.nan
        self.stopped = False
        self.hold = GripHold()
        steady = cfg.teleop.get("steady_palm")
        self.steady = SteadyPalm(model.palm, **steady) if steady else None
        self.hold_sec, self.ready_frames = float(cfg.teleop.hold_sec), ready_frames
        self.valid_run, self.last_valid, self.active, self.result = 0, -np.inf, False, None
        self.updates = self.converged = 0

    @property
    def ready(self):
        return self.valid_run >= self.ready_frames

    def reset(self):
        self.active = False
        self.hold.reset()
        self.arm.reanchor()

    def restart(self):
        """The track now follows the other physical hand: forget all history."""
        self.reset()
        self.proc.reset()
        self.thumb.reset()
        if self.steady is not None:
            self.steady.reset()
        self.valid_run = 0

    def step(self, t, det, running, R, overlap):
        r = self.result = self.proc.process(t, det, None)
        ok = not r.flags & (NO_HAND | PNP_FAIL | HIGH_REPROJ) and np.isfinite(r.T_cam_hand).all()
        out = self.palm.update(t, r.T_cam_hand, r.kp3d_cam) if ok else self.palm.missing()
        valid = out is not None
        self.valid_run = self.valid_run + 1 if valid else 0
        if valid:
            self.last_valid = t
        if self.active and (not running or t - self.last_valid > self.hold_sec):
            self.reset()
        if running and not self.active and self.ready:     # (re)start from the current arm pose
            self.active = True
            self.arm.reanchor()
        g = out.gripper if valid else np.nan
        self.thumb_value = (np.nan if not valid else thumb_out_2d(det.uv) if self.thumb_measure == "image"
                            else self.palm.thumb_lateral)       # NaN (옆으로 선 손바닥) → 상태 안 바뀜
        self.stopped = bool(valid and self.thumb_enabled
                            and self.thumb.update(t, self.palm.max_curl, self.thumb_value, g))
        T_ee = out.T_camera_ee if valid else NAN4
        rejected = False
        if valid and self.steady is not None:
            S = self.steady.update(t, r.T_cam_hand, self.proc.intr.normalized(det.uv[PALM]), g)
            rejected = S is None
            if not rejected:                               # open hand keeps the live rotation, a fist is locked anyway
                R_ee = S[:3, :3] @ self.palm.axes if g < .5 else out.T_camera_ee[:3, :3]
                T_ee = make_T(R_ee, S[:3, 3] + R_ee @ self.palm.offset)
        state = "invalid"
        if valid and not self.active:
            state = "ready" if self.ready else "waiting"
        elif valid and overlap:
            state = "overlap_hold"
            self.arm.reanchor()
        elif valid and palm_at_edge(det.uv, (self.proc.intr.width, self.proc.intr.height)):
            state = "edge_hold"
            self.hold.reset()
            self.arm.reanchor()
        elif valid and self.stopped:
            state = "paused"                               # gripper also stays as it is
            self.hold.reset()
            self.arm.reanchor()
        elif valid:
            if self.cfg.teleop.get("grip_hold", False) and self.hold.update(t, out.fist_score, g):
                state, self.arm.g = "grip_hold", float(g)
                self.arm.reanchor()
            elif rejected:
                state = "reject"                           # landmarks do not fit the hand: skip this frame
            else:
                state = self.arm.update(t, T_ee, g, R, self.cfg.teleop)
                if state in {"ok", "anchor"}:
                    self.updates += 1
                    self.converged += int(self.arm.ik.converged)
        return {"state": state, "valid": valid, "active": self.active,
                "T_camera_ee": out.T_camera_ee if valid else NAN4, "T_camera_ee_steady": NAN4 if rejected else T_ee,
                "palm_residual": self.steady.residual if valid and self.steady else np.nan, "gripper": g,
                "fist_score": out.fist_score if valid else np.nan, "paused": self.thumb.paused,
                "thumb_lateral": self.palm.thumb_lateral if valid else np.nan,
                "thumb_out_2d": thumb_out_2d(det.uv) if det is not None else np.nan,
                "max_curl": self.palm.max_curl if valid else np.nan,
                "uv": r.uv if det is not None else np.full((21, 2), np.nan),
                "kp3d_camera": r.kp3d_cam if ok else np.full((21, 3), np.nan),
                "mp_world": det.world if det is not None else np.full((21, 3), np.nan),
                "mp_uvz": det.uvz if det is not None and det.uvz is not None else np.full((21, 3), np.nan),
                "label": det.side if det is not None else "", "reprojection_px": r.reproj_px, "flags": r.flags,
                "q_cmd": self.arm.q.copy(),
                "ik_orientation_error_rad": self.arm.ik.ori_err if self.arm.ik else np.nan,
                "target": self.arm.target[0].copy() if self.arm.target else np.full(3, np.nan),
                "ik_error_m": self.arm.ik.pos_err if self.arm.ik else np.nan}

    @property
    def status(self):
        s = ("PAUSE" if self.stopped else "RUN") if self.active else ("READY" if self.ready else "wait")
        return f"{self.side[0].upper()}:{s} {self.palm.status.replace('FIST: ', '')}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.set_defaults(config="configs/bimanual_d415_piper.yaml")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--serial")
    src.add_argument("--replay", help="recorded session; no camera access, starts automatically")
    p.add_argument("--width", type=int, default=848)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--hand-model", required=True, help="right hand model")
    p.add_argument("--hand-model-left", help="left hand model (default: mirrored right model)")
    p.add_argument("--control-frame", help="fixed table-frame JSON of the same camera "
                   "(without it: teleop.cam_axes_in_base mapping and free viewer)")
    p.add_argument("--ready-frames", type=int, default=15)
    p.add_argument("--kinematic", action="store_true", help="no physics")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--record", action="store_true")
    p.add_argument("--record-depth", action="store_true", help="evaluation only; needs --record and a live camera")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--no-report", action="store_true", help="skip the automatic video/z report after recording")
    p.add_argument("--out", default="data/bimanual_d415")
    p.add_argument("--robot", choices=["dry", "live"],
                   help="real PiPER arms follow the simulated IK joints. dry: read-only; live: typed 'yes'")
    p.add_argument("--robot-arms", choices=["both", "right", "left"], default="both")
    p.add_argument("--robot-can-right", help="CAN of the right arm (default robot_real.arms.right.can)")
    p.add_argument("--robot-can-left", help="CAN of the left arm (default robot_real.arms.left.can)")
    p.add_argument("--robot-ready", choices=["home", "current"])
    p.add_argument("--robot-keep-enabled", action="store_true", help="leave torque on at exit")
    a = p.parse_args(argv)
    if a.robot == "live" and (a.replay or a.headless):
        p.error("--robot live needs a live camera and the manual Space start: drop --replay/--headless")
    if a.record_depth and (a.replay or not a.record):
        p.error("--record-depth needs a live camera and --record")
    if a.ready_frames < 1:
        p.error("frame counts must be positive")
    cfg = load_config(a.config, a.set)
    models = {"right": HandModel.load(cfg.resolve(a.hand_model))}
    if models["right"].side != "right":
        p.error("--hand-model must be a right hand model")
    models["left"] = HandModel.load(cfg.resolve(a.hand_model_left)) if a.hand_model_left else mirror_model(models["right"])
    if models["left"].side != "left":
        p.error("--hand-model-left must be a left hand model")
    root = cfg.resolve(a.out)
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=time.strftime("bi_%Y%m%d_%H%M%S_"), dir=root))
    owner = _invoking_owner()
    if owner is not None:
        os.chown(run, *owner)
    print(f"session: {run}", flush=True)
    for name, on in (("rgb", a.record), ("depth", a.record_depth)):
        if on:
            (run / name).mkdir()
    session = {"status": "starting", "app": "bimanual", "simulation": True, "physics": not a.kinematic,
               "method": "palm-fist", "raw_rgb_recorded": a.record, "raw_depth_recorded": a.record_depth,
               "left_model": "file" if a.hand_model_left else "mirrored right model",
               "replay_input": a.replay, "timestamp_note": "host receive time is not exposure time",
               "config": cfg.to_plain()}
    separate = not a.headless and sys.platform == "darwin"
    rows, pending, latencies, depth_jobs = [], [], [], deque()
    running, resets, channels = bool(a.replay or a.headless), 0, {}
    links, guard, exit_info = {}, None, {"normal": False}
    host, numbers = [], []
    started = time.monotonic()
    try:
        with ExitStack() as stack:
            source = stack.enter_context(
                RecordedColor(cfg.resolve(a.replay)) if a.replay else
                RealSenseColor(a.serial, a.width, a.height, a.fps,
                               **({"record_depth": True} if a.record_depth else {})))
            intr = source.intrinsics
            intr.save(run / "intrinsics_color.json")
            for s in SIDES:
                models[s].save(run / f"hand_model_{s}.json")
            session.update(serial=str(source.serial), device=source.device_info,
                           requested_profile={"width": intr.width, "height": intr.height})
            if a.record_depth:
                (run / "depth_info.json").write_text(json.dumps(source.depth_info, indent=2), encoding="utf-8")
                pool = ThreadPoolExecutor(max_workers=2)
                stack.callback(pool.shutdown)
            if a.control_frame:
                T = load_control_frame(cfg.resolve(a.control_frame), source.serial, intr, same_profile=False)
                sim = SimScene(cfg, list(SIDES), physics=not a.kinematic, show_viewer=not a.headless,
                               key_callback=pending.append, camera_view=(T, intr, cfg.teleop.camera_view))
                R = view_aligned_control_rotation(T[:3, :3], sim.view_info)
            else:                                          # 테이블 기준 없음: 설정의 카메라→로봇 축, 자유 시점
                T = np.eye(4)
                T[:3, :3] = R = parse_axes(cfg.teleop.cam_axes_in_base)
                sim = SimScene(cfg, list(SIDES), physics=not a.kinematic, show_viewer=not a.headless,
                               key_callback=pending.append)
            stack.callback(sim.close)
            session.update(T_control_camera=T.tolist(), R_sim_camera_control=R.tolist(), simulation_view=sim.view_info)
            tracker = stack.enter_context(HandTracker.from_config(cfg))
            associate = HandAssociator(float(cfg.teleop.hold_sec))
            channels = {s: HandChannel(s, cfg, intr, models[s], sim.arms[s], a.ready_frames)
                        for s in SIDES}
            if a.robot:
                sides = SIDES if a.robot_arms == "both" else (a.robot_arms,)
                cans = {s: {"right": a.robot_can_right, "left": a.robot_can_left}[s] for s in sides}
                links = start_robots(a.robot, cfg, sim, cans, stack, session, exit_info,
                                     ready=a.robot_ready, keep_enabled=a.robot_keep_enabled)
                guard = pair_guard(cfg, sim, links)
            preview = stack.enter_context(CameraPreview()) if separate else None
            log = stack.enter_context((run / "frames.jsonl").open("x", encoding="utf-8"))
            started, first, previous_t = time.monotonic(), None, None
            while a.max_frames is None or len(rows) < a.max_frames:
                try:
                    packet = source.read()
                except StopIteration:
                    break
                begin = time.monotonic_ns() if a.replay else packet.host_received_ns
                first = packet.host_received_ns if first is None else first
                t = (packet.host_received_ns - first) / 1e9
                if a.replay and links:             # 로봇 스레드는 실시간 → 재생도 녹화 시각에 맞춤
                    time.sleep(max(0., t - (time.monotonic() - started)))
                host.append(packet.host_received_ns)
                numbers.append(packet.frame_number)
                dets = associate.update(t, tracker.detect_all(packet.image_bgr, t))
                if associate.corrected:
                    for c in channels.values():
                        c.restart()
                overlap = len(dets) == 2 and palms_overlap(dets["right"], dets["left"])
                side_rows = {s: channels[s].step(t, dets.get(s), running, R, overlap) for s in SIDES}
                if links:
                    enabled = {s: running and channels[s].active for s in links}
                    states = {s: side_rows[s]["state"] for s in links}
                    if guard is not None:
                        command_robots(links, guard, enabled, states)
                    else:
                        for s, link in links.items():
                            command_robot(link, enabled[s], states[s])
                    if running and any_faulted(links):
                        running = False
                        for c in channels.values():
                            c.reset()
                        print("robot FAULT → 정지 (q 로 종료 후 원인 확인)", flush=True)
                status = ("RUN" if running else "SPACE to start") + f" scale {cfg.teleop.pos_scale:.2f} rot {cfg.teleop.rot_scale:.2f} {cfg.teleop.get('rot_mode', 'full')} | " + \
                    "  ".join(c.status + (" GRASP" if sim.guide and in_grasp(sim.model, sim.data, c.arm, sim.guide) else "")
                              for c in channels.values()) + (" | HANDS OVERLAP" if overlap else "")
                robot_line = "  ".join(f"ROBOT {s[0].upper()}:{link.bridge.short_status()} {link.result}"
                                       for s, link in links.items())
                sim.set_status(f"{robot_line} | {status}" if links else status)   # 라벨 99바이트: 로봇 상태를 앞에
                sim.step(t - previous_t if a.replay and previous_t is not None else None)
                previous_t = t
                latencies.append((time.monotonic_ns() - begin) / 1e6)
                row = {"t": t, "frame_number": packet.frame_number, "host_received_ns": packet.host_received_ns,
                       "sensor_timestamp_ms": packet.sensor_timestamp_ms, "running": running, "overlap": overlap,
                       "pos_scale": float(cfg.teleop.pos_scale), "rot_scale": float(cfg.teleop.rot_scale), "rot_mode": cfg.teleop.get("rot_mode", "full"), "side_corrected": associate.corrected, "sim_reset_count": resets,
                       "sim_qpos": sim.data.qpos.copy()}
                row.update({f"{k}_{s}": v for s in SIDES for k, v in side_rows[s].items()})
                if links:
                    row.update(robot_fields(links, suffix=True))
                rows.append(row)
                meta = {"frame_number": packet.frame_number, "sensor_timestamp_ms": packet.sensor_timestamp_ms,
                        "timestamp_domain": packet.timestamp_domain, "host_received_ns": packet.host_received_ns,
                        "metadata": packet.metadata}
                name = f"{len(rows) - 1:06d}.png"
                if a.record:
                    if not cv2.imwrite(str(run / "rgb" / name), packet.image_bgr):
                        raise OSError(f"could not save rgb/{name}")
                    meta["image"] = f"rgb/{name}"
                if a.record_depth:
                    meta["depth"] = None
                    if packet.depth_raw is not None:
                        depth_jobs.append(pool.submit(_write_depth, run / "depth" / name, packet.depth_raw))
                        meta.update(depth=f"depth/{name}", **packet.depth_meta)
                    while depth_jobs and (depth_jobs[0].done() or len(depth_jobs) > 30):
                        depth_jobs.popleft().result()
                log.write(json.dumps(meta) + "\n")
                log.flush()
                key = -1
                if not a.headless:
                    vis = packet.image_bgr.copy()
                    for s in SIDES:
                        if s in dets:
                            vis = draw_frame(vis, intr, channels[s].result, models[s].palm, hud=False)
                            c = channels[s]
                            word = f"{s.upper()} {'PAUSE' if c.stopped else ('RUN' if c.active else '')} thumb {c.thumb_value:.2f}"
                            cv2.putText(vis, word, tuple(np.rint(dets[s].uv[0]).astype(int).tolist()),
                                        cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 80, 0) if s == "left" else (0, 80, 255), 2)
                    put_lines(vis, [status] + ([robot_line] if links else []) +
                              [("thumb under palm = PAUSE" if channels["right"].thumb_enabled else "hand out of view = that arm holds")
                               + " | SPACE all  R reset  [ ] scale  , . rot  Y yaw/full  Q quit"
                               + ("  E robot E-STOP" if links else "")], scale=.55)
                    if preview is not None:
                        pending.extend(preview.show(vis))
                    else:
                        cv2.imshow("Hand2Act bimanual", vis)
                        key = normalize_key(cv2.waitKeyEx(1))
                if pending:
                    key = pending.pop(0)
                if key in (27, 256, ord("q"), ord("Q")) or not sim.running:
                    break
                if key in (ord("e"), ord("E")) and links:
                    for link in links.values():
                        link.bridge.estop()
                    running = False
                    for c in channels.values():
                        c.reset()
                if key == 32:
                    if links and not running and (any_faulted(links) or not all_ready(links)):
                        print("robot not ready (" + ", ".join(f"{s}: {l.bridge.mode}" for s, l in links.items())
                              + "); start blocked", flush=True)
                    else:
                        running = not running and any(c.ready for c in channels.values())
                        for c in channels.values():
                            c.reset()
                if key in (ord("r"), ord("R")):
                    sim.reset()
                    running, resets = False, resets + 1
                    for c in channels.values():
                        c.reset()
                    for link in links.values():
                        if link.bridge.move_to(np.degrees(link.arm.home), link.rcfg["gripper_open_mm"]):
                            print(f"robot {link.side}: moving to the home pose; SPACE after it arrives", flush=True)
                    print("simulation reset: SPACE to start", flush=True)
                if key in (ord("y"), ord("Y")):
                    cfg.teleop["rot_mode"] = "full" if cfg.teleop.get("rot_mode") == "yaw" else "yaw"
                    for c in channels.values():
                        c.arm.reanchor()
                    print(f"rot_mode {cfg.teleop.rot_mode}", flush=True)
                if key in (ord(","), ord(".")):
                    step = .25 if key == ord(".") else -.25
                    cfg.teleop["rot_scale"] = float(np.clip(cfg.teleop.rot_scale + step, 0., 1.))
                    for c in channels.values():
                        c.arm.reanchor()
                    print(f"rot_scale {cfg.teleop.rot_scale:.2f}", flush=True)
                if key in (ord("["), ord("]")):
                    step = .25 if key == ord("]") else -.25
                    cfg.teleop["pos_scale"] = float(np.clip(cfg.teleop.pos_scale + step, .25, 4.))
                    for c in channels.values():
                        c.arm.reanchor()                   # no jump when the scale changes
                    print(f"pos_scale {cfg.teleop.pos_scale:.2f}", flush=True)
            exit_info["normal"] = True     # q·창 닫기·끝 (Ctrl+C·예외는 여기 오지 않음)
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
        span = (host[-1] - host[0]) / 1e9 if len(host) > 1 else 0.
        session["summary"] = {
            "processed_frames": len(rows), "elapsed_sec": time.monotonic() - started,
            "receive_fps": (len(rows) - 1) / span if span > 0 else None,
            "frame_number_gaps": int(np.maximum(np.diff(numbers) - 1, 0).sum()),
            "both_hands_frames": int(sum(np.isfinite(r["uv_right"]).all() and np.isfinite(r["uv_left"]).all() for r in rows)),
            "overlap_frames": int(sum(r["overlap"] for r in rows)),
            "host_receive_to_pose_and_sim_ms": _distribution(latencies),
            **{s: {"valid_frames": int(sum(r[f"valid_{s}"] for r in rows)),
                   "label_mismatch_frames": int(sum(r[f"label_{s}"] not in ("", s) for r in rows)),
                   "updates": c.updates, "ik_converged": c.converged} for s, c in channels.items()},
            "robot": {s: l.bridge.summary() for s, l in links.items()} or None}
        for s, c in channels.items():
            c.palm.save(run / f"palm_plane_{s}.json")
        if rows:
            np.savez_compressed(run / "poses.npz", **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
        (run / "session.json").write_text(json.dumps(session, indent=2), encoding="utf-8")
        if owner is not None:
            for path in run.rglob("*"):
                os.chown(path, *owner, follow_symlinks=False)
        print(json.dumps(session["summary"], indent=2), flush=True)
        if a.record and not a.replay and not a.no_report and rows and a.control_frame:
            start_report(run, owner)
    return run


if __name__ == "__main__":
    main()
