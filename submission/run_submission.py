"""Hand2Act submission: simulation, offline PiPER dry run and explicit Linux robot modes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from run_sim import ROOT, main as simulation_main, verify_bundle


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("playback", "track", "sim-live", "robot-dry",
                                     "robot-check", "robot-camera-dry", "robot-live"), default="playback")
    p.add_argument("--check", action="store_true", help="verify bundled file hashes without opening devices")
    p.add_argument("--plan", action="store_true", help="print delegated arguments without opening devices")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--speed", type=float, default=1.0, help="saved playback speed only")
    p.add_argument("--serial", help="actual RealSense SDK serial, required for camera input")
    p.add_argument("--control-frame", type=Path, help="optional current fixed-camera transform")
    p.add_argument("--hand-model", type=Path, help="right-hand model; default is the archived operator's model")
    p.add_argument("--hand-model-left", type=Path)
    p.add_argument("--arms", choices=("both", "right", "left"), default="both")
    p.add_argument("--can-right", default="can_slave")
    p.add_argument("--can-left", default="can_master")
    p.add_argument("--robot-ready", choices=("home", "current"), default="home")
    a = p.parse_args(argv)
    if a.max_frames is not None and a.max_frames <= 0:
        p.error("max-frames must be positive")
    physical = a.mode in ("robot-check", "robot-camera-dry", "robot-live")
    if a.mode == "robot-live" and a.headless:
        p.error("robot-live requires the manual GUI Space start; no --headless")
    if a.mode in ("robot-camera-dry", "robot-live") and not a.serial:
        p.error(f"{a.mode} needs --serial (the anonymized sample serial D415 is not a device ID)")
    if a.mode in ("robot-camera-dry", "robot-live") and a.serial == "D415":
        p.error("Use the actual SDK serial, not the anonymized D415 label")
    if physical and sys.platform != "linux" and not a.plan and not a.check:
        p.error("Physical PiPER modes require the Linux SocketCAN host; use robot-dry without hardware")
    meta = verify_bundle()
    if a.check:
        print(json.dumps({"verified_files": len(meta["sha256"]), "source_commit": meta["source_commit"]}))
        return
    if a.mode in ("playback", "track", "sim-live"):
        delegated = ["--mode", "live" if a.mode == "sim-live" else a.mode, "--speed", str(a.speed)]
        if a.headless:
            delegated += ["--headless"]
        if a.max_frames:
            delegated += ["--max-frames", str(a.max_frames)]
        if a.serial:
            delegated += ["--serial", a.serial]
        if a.control_frame:
            delegated += ["--control-frame", str(a.control_frame.resolve())]
        if a.plan:
            print(json.dumps({"entry": "run_sim.py", "args": delegated}, indent=2))
            return
        simulation_main(delegated)
        return
    if a.mode == "robot-check":
        cans = [a.can_right, a.can_left] if a.arms == "both" else [a.can_right if a.arms == "right" else a.can_left]
        commands = [["--config", str(ROOT / "configs" / "mono_d415_piper_real.yaml"), "--can", can] for can in cans]
        if a.plan:
            print(json.dumps({"entry": "handdata.apps.piper_check", "args_per_arm": commands}, indent=2))
            return
        from handdata.apps.piper_check import main as check_robot
        for command in commands:
            check_robot(command)
        return
    demo = ROOT / "sample" / "rgb_demo"
    models = demo if a.mode == "robot-dry" else ROOT / "sample" / "latest"
    right = a.hand_model.resolve() if a.hand_model else models / "hand_model_right.json"
    left = a.hand_model_left.resolve() if a.hand_model_left else (models / "hand_model_left.json" if not a.hand_model else None)
    command = ["--config", str(ROOT / "configs" / "bimanual_d435i_piper_real.yaml"),
               "--hand-model", str(right), "--robot", "live" if a.mode == "robot-live" else "dry",
               "--robot-arms", a.arms, "--robot-ready", a.robot_ready,
               "--robot-can-right", "none" if a.mode == "robot-dry" else a.can_right,
               "--robot-can-left", "none" if a.mode == "robot-dry" else a.can_left,
               "--out", str(ROOT / "outputs"), "--no-report"]
    if left:
        command += ["--hand-model-left", str(left)]
    command += ["--replay", str(demo)] if a.mode == "robot-dry" else ["--serial", a.serial]
    if a.mode == "robot-live":
        command.append("--record")
    if a.control_frame:
        command += ["--control-frame", str(a.control_frame.resolve())]
    if a.headless:
        command.append("--headless")
    if a.max_frames:
        command += ["--max-frames", str(a.max_frames)]
    if a.plan:
        print(json.dumps({"entry": "handdata.apps.bimanual_realsense", "args": command}, indent=2))
        return
    from handdata.apps.bimanual_realsense import main as run_bimanual
    run = run_bimanual(command)
    result = json.loads((run / "session.json").read_text(encoding="utf-8"))
    if result["status"] not in ("finished", "interrupted"):
        raise ValueError(f"Run did not finish: {result['status']}: {result.get('error', '')}")
    if a.mode == "robot-dry":
        summaries = result["summary"]["robot"]
        if not summaries or any(s["sent_ticks"] != 0 or s["fault"] for s in summaries.values()):
            raise ValueError("Offline dry verification failed: transmission count or bridge fault")
        print(json.dumps({"offline_dry": "passed", "can": "none (EchoPiper)",
                          "sent_ticks": {s: r["sent_ticks"] for s, r in summaries.items()}}))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, ImportError) as exc:
        raise SystemExit(f"Hand2Act submission: {exc}") from exc
