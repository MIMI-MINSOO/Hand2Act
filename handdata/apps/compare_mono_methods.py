"""Compare recorded pinch and palm-fist controls on identical detections.

Hold/gesture labels are user supplied. No independent 3D accuracy is measured.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.spatial.transform import Rotation

from ..config import _wrap
from ..core.camera import Intrinsics
from ..core.filters import segments
from .teleop import ArmTeleop, SimScene


def distribution(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return ({"median": float(np.median(values)), "p95": float(np.percentile(values, 95)),
             "max": float(np.max(values))} if len(values) else None)


def compare_session(path, simulate=True):
    path = Path(path)
    session = json.loads((path / "session.json").read_text())
    data = np.load(path / "poses.npz")
    required = {"palm_fist_valid", "T_camera_ee_palm_fist", "phase"}
    if not required.issubset(data.files):
        raise ValueError("record or replay with --compare-methods first")
    t = data["t"]
    starts = [np.flatnonzero(data[f"{m}_valid"]) for m in ("pinch", "palm_fist")]
    ready_at = max(int(ii[0]) for ii in starts) if all(len(ii) for ii in starts) else len(t)
    after_ready = np.arange(len(t)) >= ready_at
    common = data["pinch_valid"] & data["palm_fist_valid"] & after_ready
    report = {"input": str(path.resolve()), "frames": len(t),
              "both_methods_ready_sec": float(t[ready_at]) if ready_at < len(t) else None,
              "common_valid_frames": int(common.sum()),
              "interpretation": "Same detections/palm PnP; different pose reference and gripper gesture. Hold stability, label consistency and IK residual are proxies, not absolute 3D accuracy.",
              "winner": None, "winner_reason": "Independent pose/gesture ground truth and repeated labeled trials are required.",
              "methods": {}}
    scene = None
    if simulate and session.get("simulation"):
        cfg = _wrap(session["config"])
        cfg["_root"] = str(Path(__file__).resolve().parents[2])
        intr = Intrinsics.load(path / "intrinsics_color.json")
        kwargs = {}
        if session.get("simulation_view"):
            kwargs["camera_view"] = (np.array(session["T_control_camera"]), intr, cfg.teleop.camera_view)
        scene = SimScene(cfg, [cfg.hand.side], False, show_viewer=False, **kwargs)
    try:
        for method in ("pinch", "palm_fist"):
            valid = data[f"{method}_valid"].astype(bool)
            pose, g = data[f"T_camera_ee_{method}"], data[f"gripper_{method}"]
            pair = common[1:] & common[:-1] & (np.diff(t) <= .2)
            dp = np.linalg.norm(np.diff(pose[:, :3, 3], axis=0), axis=1)[pair]
            ii = np.flatnonzero(pair)
            dr = np.degrees(Rotation.from_matrix(pose[ii + 1, :3, :3] @ pose[ii, :3, :3].transpose(0, 2, 1)).magnitude()) if len(ii) else []
            metrics = {"valid_frames": int(valid.sum()),
                       "valid_ratio_after_both_ready": float(valid[after_ready].mean()) if after_ready.any() else None,
                       "position_step_mm": distribution(dp * 1000), "rotation_step_deg": distribution(dr),
                       "jump_frames_80mm_or_45deg": int(np.count_nonzero((dp > .08) | (np.asarray(dr) > 45))),
                       "labeled_holds": {}}
            for phase, expected in (("open_hold", 1.), ("closed_hold", 0.)):
                label = data["phase"] == phase
                use = label & valid & after_ready
                jitter, rotation_jitter = [], []
                for a, b in segments(use):
                    keep = np.arange(a, b)[t[a:b] >= t[a] + .5]
                    if len(keep) < 10 or t[b - 1] - t[a] < 1.:
                        continue
                    p = pose[keep, :3, 3]
                    jitter.extend(np.linalg.norm(p - np.median(p, axis=0), axis=1) * 1000)
                    rotations = Rotation.from_matrix(pose[keep, :3, :3])
                    rotation_jitter.extend(np.degrees((rotations.mean().inv() * rotations).magnitude()))
                metrics["labeled_holds"][phase] = {
                    "labeled_frames": int(label.sum()), "valid_labeled_frames": int(use.sum()),
                    "gripper_label_agreement": float(np.mean((g[use] >= .5) == bool(expected))) if use.any() else None,
                    "position_stability_mm": distribution(jitter),
                    "orientation_stability_deg": distribution(rotation_jitter)}
            if scene is not None:
                arm = ArmTeleop(cfg, scene.model, cfg.hand.side, cfg.arms[cfg.hand.side])
                errors, converged = [], 0
                enabled = data["sim_control_enabled"]
                for i in range(len(t)):
                    if not enabled[i] or not after_ready[i] or data["state"][i] == "anchor":
                        arm.reanchor()
                    if enabled[i] and valid[i] and after_ready[i]:
                        state = arm.update(t[i], pose[i], g[i], np.array(session["R_sim_camera_control"]), cfg.teleop)
                        if state in ("ok", "anchor"):
                            errors.append(arm.ik.pos_err * 1000)
                            converged += int(arm.ik.converged)
                metrics["ik"] = {"updates": len(errors), "converged": converged,
                                  "position_residual_mm": distribution(errors)}
            report["methods"][method] = metrics
    finally:
        if scene is not None:
            scene.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/mono_method_comparisons"))
    parser.add_argument("--no-sim", action="store_true")
    args = parser.parse_args()
    report = compare_session(args.session, simulate=not args.no_sim)
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=time.strftime("comparison_%Y%m%d_%H%M%S_"), dir=args.out))
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report: {out / 'report.json'}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
