"""Compare recorded RGB-only teleop motion with a depth-based reference (offline).

    python -m handdata.apps.depth_compare extract <session>          # raw depth -> depth_patches.npz
    python -m handdata.apps.depth_compare compare <session|bundle>   # report.json, errors.csv
    python -m handdata.apps.depth_compare compare <session> --video  # + comparison.mp4
    python -m handdata.apps.depth_compare bundle <session> --out DIR # numeric files only, no images

Depth is an evaluation reference: skin surface, same 2D landmarks, possible RGB/depth
time offset. It is not absolute joint ground truth and is never used for control.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import tempfile
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..config import _wrap
from ..core.camera import Intrinsics
from ..core.depth_reference import (PATCH, align_depth_to_color, landmark_patches,
                                    palm_pose_from_depth)
from ..core.geometry import make_T, parse_axes
from .teleop import SimScene

ROOT = Path(__file__).resolve().parents[2]
NUMERIC = ("poses.npz", "session.json", "intrinsics_color.json", "depth_info.json",
           "palm_plane.json", "hand_model.json", "frames.jsonl", "depth_patches.npz")


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def frames_of(session):
    return [json.loads(x) for x in (session / "frames.jsonl").read_text(encoding="utf-8").splitlines()]


def extract(session):
    """Align every raw depth frame once and keep 21 small landmark patches."""
    out = session / "depth_patches.npz"
    if out.exists():
        raise FileExistsError(out)
    info, intr = _json(session / "depth_info.json"), Intrinsics.load(session / "intrinsics_color.json")
    if np.any(np.asarray(intr.dist) != 0):
        raise ValueError("nonzero color distortion is not supported")
    data, frames = np.load(session / "poses.npz"), frames_of(session)
    uv = data["uv"]
    if len(uv) != len(frames):
        raise ValueError("poses.npz and frames.jsonl differ in length")
    patches = np.zeros((len(uv), 21, PATCH, PATCH), np.uint16)
    dt = np.full(len(uv), np.nan)
    for i, f in enumerate(frames):
        if not f.get("depth"):
            continue
        if f["depth_timestamp_domain"] == f["timestamp_domain"]:
            dt[i] = f["depth_sensor_timestamp_ms"] - f["sensor_timestamp_ms"]
        if np.isfinite(uv[i]).all():
            raw = cv2.imread(str(session / f["depth"]), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.dtype != np.uint16:
                raise OSError(f"could not decode {f['depth']}")
            patches[i] = landmark_patches(align_depth_to_color(raw, info, intr.K, (intr.width, intr.height)), uv[i])
    np.savez_compressed(out, patches=patches, depth_minus_color_ms=dt)
    return out


def reference_ee(session):
    """-> per-frame reference EE pose in the camera frame (NaN if unavailable), residuals."""
    s, data = _json(session / "session.json"), np.load(session / "poses.npz")
    if s["method"] != "palm-fist":
        raise ValueError("depth reference supports --method palm-fist sessions only")
    K = np.asarray(Intrinsics.load(session / "intrinsics_color.json").K)
    model = np.asarray(_json(session / "hand_model.json")["palm"])
    plane = np.asarray(_json(session / "palm_plane.json")["T_hand_plane"])
    r = _wrap(s["config"]).retarget
    axes = parse_axes(r.tool_axes_in_palm) @ Rotation.from_euler("xyz", r.extra_rpy_deg, degrees=True).as_matrix()
    patches = np.load(session / "depth_patches.npz")["patches"]
    n = len(data["t"])
    T_ref, residual = np.full((n, 4, 4), np.nan), np.full(n, np.nan)
    for i in range(n):
        if not np.isfinite(data["uv"][i]).all():
            continue
        fit = palm_pose_from_depth(patches[i], data["uv"][i], K, model)
        if fit is not None:
            T, residual[i], _ = fit
            T = T @ plane
            R = T[:3, :3] @ axes
            T_ref[i] = make_T(R, T[:3, 3] + R @ np.asarray(r.tcp_offset, float))
    return T_ref, residual


def split_segments(t, use, breaks, max_gap):
    """Contiguous runs of `use`; a gap > max_gap or any break frame starts a new run."""
    runs, run = [], []
    for i in range(len(t)):
        if breaks[i] or (run and t[i] - t[run[-1]] > max_gap):
            if len(run) > 1:
                runs.append(run)
            run = []
        if use[i]:
            run.append(i)
    if len(run) > 1:
        runs.append(run)
    return runs


def stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return {"n": int(len(x)), "mean": float(x.mean()), "rmse": float(np.sqrt((x ** 2).mean())),
            "median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max())}


def _scene(s, session, physics):
    cfg = _wrap(s["config"])
    cfg["_root"] = str(ROOT)
    kw = {}
    if s.get("simulation_view"):
        kw["camera_view"] = (np.array(s["T_control_camera"]), Intrinsics.load(session / "intrinsics_color.json"),
                             cfg.teleop.camera_view)
    return cfg, SimScene(cfg, [cfg.hand.side], physics, show_viewer=False, **kw)


def simulate(session, s, data, poses, common):
    """Replay recorded start/stop, grip-hold and reset events with the given EE poses."""
    cfg, scene = _scene(s, session, bool(s.get("physics")))
    arm, R = scene.arms[cfg.hand.side], np.asarray(s["R_sim_camera_control"])
    n, t = len(data["t"]), data["t"]
    resets = data["sim_reset_count"] if "sim_reset_count" in data else np.zeros(n, int)
    target, qpos, was = np.full((n, 3), np.nan), np.zeros((n, scene.model.nq)), False
    for i in range(n):
        if i and resets[i] != resets[i - 1]:
            scene.reset()
        en = bool(data["sim_control_enabled"][i])
        if en != was:
            arm.reanchor()
        was = en
        if en and data["state"][i] == "grip_hold":
            arm.g = float(data["gripper"][i])
            arm.reanchor()
        elif en and common[i]:
            arm.update(t[i], poses[i], data["gripper"][i], R, cfg.teleop)
            target[i] = arm.target[0]
        scene.step(t[i] - t[i - 1] if i else 1 / 30)
        qpos[i] = scene.data.qpos
    return target, qpos


def compare(session, out, video=False):
    s, data = _json(session / "session.json"), np.load(session / "poses.npz")
    T_ref, residual = reference_ee(session)
    T_est, t, n = data["T_camera_ee"], data["t"], len(data["t"])
    est_ok, ref_ok = data["valid_camera_pose"].astype(bool), np.isfinite(T_ref[:, 0, 0])
    common = est_ok & ref_ok
    en = data["sim_control_enabled"].astype(bool)
    resets = data["sim_reset_count"] if "sim_reset_count" in data else np.zeros(n, int)
    breaks = ~en | (data["state"] == "grip_hold") | np.r_[False, np.diff(resets) != 0]
    cfg = _wrap(s["config"])
    runs = split_segments(t, common & ~breaks, breaks, float(cfg.teleop.get("hold_sec", .4)))
    R, scale = np.asarray(s["R_sim_camera_control"]), float(cfg.teleop.pos_scale)

    # 1) camera frame: raw difference (includes skin-surface offset)
    d_cam = np.full((n, 3), np.nan)
    d_cam[common] = T_est[common, :3, 3] - T_ref[common, :3, 3]
    rot = np.full(n, np.nan)
    rot[common] = np.degrees(Rotation.from_matrix(
        T_est[common, :3, :3] @ np.swapaxes(T_ref[common, :3, :3], 1, 2)).magnitude())
    # 2) relative motion in robot axes, anchored at each segment start (what teleop uses)
    move_est, move_ref = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
    demeaned, seg = np.full((n, 3), np.nan), np.full(n, -1)
    for k, run in enumerate(runs):
        for P, out_arr in ((T_est, move_est), (T_ref, move_ref)):
            out_arr[run] = scale * (P[run, :3, 3] - P[run[0], :3, 3]) @ R.T
        e = move_est[run] - move_ref[run]
        demeaned[run], seg[run] = e - e.mean(0), k
    err = move_est - move_ref
    m = seg >= 0
    gain = {}
    for a, name in enumerate("xyz"):
        x = np.concatenate([move_ref[r, a] - move_ref[r, a].mean() for r in runs]) if runs else np.zeros(0)
        y = np.concatenate([move_est[r, a] - move_est[r, a].mean() for r in runs]) if runs else np.zeros(0)
        gain[name] = float(x @ y / (x @ x)) if len(x) and x @ x > 1e-6 else None
    # 3) robot: same control code, two inputs
    q_est, q_ref = simulate(session, s, data, T_est, common), simulate(session, s, data, T_ref, common)
    tgt = np.linalg.norm(q_est[0] - q_ref[0], axis=1)
    norm = lambda e: np.linalg.norm(e, axis=1) * 1e3
    report = {
        "input": session.name, "reference": "depth skin surface at the same MediaPipe palm pixels; not absolute joint GT",
        "frames": n, "estimate_valid": int(est_ok.sum()), "reference_valid": int(ref_ok.sum()),
        "common": int(common.sum()), "reference_coverage_of_estimate": float(common.sum() / max(est_ok.sum(), 1)),
        "segments": len(runs), "segment_frames": int(m.sum()),
        "reference_fit_residual_mm": stats(residual * 1e3),
        "depth_minus_color_ms": stats(np.load(session / "depth_patches.npz")["depth_minus_color_ms"]),
        "camera_frame_raw_difference_mm": {"norm": stats(norm(d_cam)),
                                           **{f"mean_{a}": float(np.nanmean(d_cam[:, i]) * 1e3) if common.any() else None
                                              for i, a in enumerate("xyz")},
                                           **{f"std_{a}": float(np.nanstd(d_cam[:, i]) * 1e3) if common.any() else None
                                              for i, a in enumerate("xyz")}},
        "rotation_difference_deg": stats(rot),
        "relative_motion_error_mm": {"norm": stats(norm(err)), **{a: stats(np.abs(err[:, i]) * 1e3) for i, a in enumerate("xyz")}},
        "relative_motion_error_segment_mean_removed_mm": {"norm": stats(norm(demeaned))},
        "motion_gain_est_over_ref": gain,
        "robot_target_difference_accumulated_mm": stats(tgt * 1e3),
        "robot_axes": "x forward, y left, z up (simulation); cam x right, y down, z forward"}
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (out / "errors.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t", "segment", "state", "est_x", "est_y", "est_z", "ref_x", "ref_y", "ref_z",
                    "err_x", "err_y", "err_z", "err_norm", "rot_diff_deg", "target_diff", "ref_residual"])
        for i in np.flatnonzero(m):
            w.writerow([i, f"{t[i]:.4f}", seg[i], data["state"][i]] + [f"{v * 1e3:.2f}" for v in (*move_est[i], *move_ref[i], *err[i])]
                       + [f"{np.linalg.norm(err[i]) * 1e3:.2f}", f"{rot[i]:.2f}", f"{tgt[i] * 1e3:.2f}", f"{residual[i] * 1e3:.2f}"])
    if video:
        render(session, s, data, T_ref, common, q_ref[1], err, out / "comparison.mp4")
    return report


def render(session, s, data, T_ref, common, q_ref, err, path):
    """RGB | recorded motion | depth-reference motion."""
    import mujoco
    intr = Intrinsics.load(session / "intrinsics_color.json")
    _, scene = _scene(s, session, False)
    model, frames = scene.model, frames_of(session)
    camera = scene.view_info["camera"] if scene.view_info else -1
    fps = float(np.clip(1 / np.median(np.diff(data["t"])), 1, 60))
    size = (640, 480)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size[0] * 3, size[1]))
    if not writer.isOpened():
        raise OSError("could not open the MP4 writer")
    d = mujoco.MjData(model)
    with mujoco.Renderer(model, size[1], size[0]) as renderer:
        def view(q):
            d.qpos[:] = q
            mujoco.mj_forward(model, d)
            renderer.update_scene(d, camera=camera)
            return cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

        def label(im, *lines):
            for k, x in enumerate(lines):
                if x:
                    cv2.rectangle(im, (4, 6 + 24 * k), (400, 30 + 24 * k), (0, 0, 0), -1)
                cv2.putText(im, x, (10, 26 + 24 * k), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 1, cv2.LINE_AA)
            return im

        for i, f in enumerate(frames):
            rgb = cv2.imread(str(session / f["image"])) if f.get("image") else None
            rgb = np.zeros((size[1], size[0], 3), np.uint8) if rgb is None else cv2.resize(rgb, size)
            sx = np.array([size[0] / intr.width, size[1] / intr.height])
            for T, color in ((data["T_camera_ee"][i], (0, 200, 255)), (T_ref[i], (255, 80, 0))):
                p = T[:3, 3]
                if np.isfinite(p).all() and p[2] > 0:
                    q = np.array([intr.K[0, 0] * p[0] / p[2] + intr.K[0, 2], intr.K[1, 1] * p[1] / p[2] + intr.K[1, 2]]) * sx
                    cv2.circle(rgb, tuple(np.rint(q).astype(int).tolist()), 7, color, 2)
            e = err[i] * 1e3
            text = f"err {np.linalg.norm(e):.0f} mm (x{e[0]:+.0f} y{e[1]:+.0f} z{e[2]:+.0f})" if np.isfinite(e).all() else "no comparison"
            writer.write(np.hstack([label(rgb, f"t={data['t'][i]:.2f}s {data['state'][i]}", "yellow: RGB PnP  blue: depth ref"),
                                    label(view(data["sim_qpos"][i]), "recorded (RGB PnP)"),
                                    label(view(q_ref[i]), "depth reference", text, "" if common[i] else "no depth/pose")]))
    writer.release()


def bundle(session, out):
    """Copy numeric files only; redact the serial and local absolute paths."""
    if not (session / "depth_patches.npz").exists():
        extract(session)
    out.mkdir(parents=True, exist_ok=False)
    serial = str(_json(session / "session.json")["serial"])
    for name in NUMERIC:
        if name.endswith(".npz"):
            shutil.copyfile(session / name, out / name)
            continue
        text = (session / name).read_text(encoding="utf-8")
        text = text.replace(str(ROOT) + "/", "").replace(serial, "D415").replace(str(Path.home()), "~")
        (out / name).write_text(text, encoding="utf-8")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["extract", "compare", "bundle"])
    p.add_argument("session", type=Path)
    p.add_argument("--video", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    session = a.session.resolve()
    if a.command == "extract":
        print(extract(session))
        return
    if a.command == "bundle":
        if a.out is None:
            p.error("bundle needs --out")
        print(bundle(session, a.out))
        return
    if not (session / "depth_patches.npz").exists():
        extract(session)
    root = a.out or ROOT / "results/depth_compare"
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=time.strftime("compare_%Y%m%d_%H%M%S_"), dir=root))
    print(json.dumps(compare(session, out, a.video), indent=2))
    print(out)


if __name__ == "__main__":
    main()
