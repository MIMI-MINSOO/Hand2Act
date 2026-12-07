"""Portable simulation entry point; no physical robot commands."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parent
if not (ROOT / "handdata").is_dir():  # Running the source launcher inside the repository.
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))


def verify_bundle():
    manifest = ROOT / "MANIFEST.json"
    if not manifest.exists():
        raise ValueError("Build the submission ZIP first: python scripts/build_sim_submission.py")
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    for name, expected in meta["sha256"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError(f"Missing bundle file: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Bundle file changed: {name}")
    return meta


def playback(session_path, headless=False, max_frames=None, speed=1.0):
    """Display saved simulation qpos, never re-send recorded real-robot commands."""
    import mujoco
    import numpy as np
    from handdata.config import _wrap
    from handdata.apps.teleop import SimScene

    session = json.loads((session_path / "session.json").read_text(encoding="utf-8"))
    cfg = _wrap(session["config"])
    cfg["_root"] = str(ROOT)
    with np.load(session_path / "poses.npz", allow_pickle=False) as data:
        t, qpos = data["t"].copy(), data["sim_qpos"].copy()
    if t.ndim != 1 or len(t) == 0 or len(qpos) != len(t):
        raise ValueError("Empty or inconsistent recorded trajectory")
    if not np.isfinite(t).all() or not np.isfinite(qpos).all() or np.any(np.diff(t) < 0):
        raise ValueError("Trajectory must be finite and timestamps nondecreasing")
    if max_frames:
        t, qpos = t[:max_frames], qpos[:max_frames]
    scene = SimScene(cfg, ["right", "left"], False, show_viewer=not headless)
    processed = 0
    try:
        if qpos.shape != (len(t), scene.model.nq):
            raise ValueError(f"qpos shape {qpos.shape} does not match model nq={scene.model.nq}")
        start = time.monotonic()
        for i, stamp in enumerate(t):
            if scene.viewer is not None:
                if not scene.viewer.is_running():
                    break
                remaining = float(stamp - t[0]) / speed - (time.monotonic() - start)
                while remaining > 0 and scene.viewer.is_running():
                    time.sleep(min(remaining, .02))
                    remaining = float(stamp - t[0]) / speed - (time.monotonic() - start)
            scene.data.qpos[:] = qpos[i]
            scene.data.time = float(stamp)
            mujoco.mj_forward(scene.model, scene.data)
            if not np.isfinite(scene.data.site_xpos).all():
                raise ValueError(f"Nonfinite forward kinematics at frame {i}")
            if scene.viewer is not None:
                scene.viewer.sync()
            processed += 1
        print(json.dumps({"mode": "playback", "frames": processed,
                          "recorded_span_sec": float(t[-1] - t[0]),
                          "meaning": "saved sim_qpos + FK; no new tracking, IK or physics"}, indent=2))
    finally:
        scene.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("playback", "track", "live"), default="playback")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--check", action="store_true", help="verify all bundled files, without running a scene")
    p.add_argument("--serial", help="D415 SDK serial for live simulation")
    p.add_argument("--control-frame", type=Path, help="your fixed-camera control frame for live mode")
    a = p.parse_args(argv)
    if a.speed <= 0 or (a.max_frames is not None and a.max_frames <= 0):
        p.error("speed and frame count must be positive")
    if a.mode == "live" and (not a.serial or not a.control_frame):
        p.error("live needs --serial and --control-frame")
    meta = verify_bundle()
    if a.check:
        print(json.dumps({"verified_files": len(meta["sha256"]), "source_commit": meta["source_commit"]}))
        return
    if a.mode == "playback":
        playback(ROOT / "sample" / "latest", a.headless, a.max_frames, a.speed)
        return
    # Optional MediaPipe/SDK dependencies are imported only for the tracking paths.
    from handdata.apps.bimanual_realsense import main as run_tracking
    demo = ROOT / "sample" / "rgb_demo"
    args = ["--config", str(ROOT / "configs" / "bimanual_d415_piper.yaml"),
            "--hand-model", str(demo / "hand_model_right.json"),
            "--hand-model-left", str(demo / "hand_model_left.json"),
            "--control-frame", str(a.control_frame.resolve() if a.mode == "live" else demo / "control_frame.json"),
            "--out", str(ROOT / "outputs"), "--no-report"]
    args += ["--serial", a.serial] if a.mode == "live" else ["--replay", str(demo)]
    if a.headless:
        args.append("--headless")
    if a.max_frames:
        args += ["--max-frames", str(a.max_frames)]
    # Existing code resolves assets relative to configs/; it does not need caller cwd.
    run_tracking(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, ImportError) as exc:
        raise SystemExit(f"Simulation submission: {exc}") from exc
