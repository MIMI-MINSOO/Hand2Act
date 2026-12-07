"""Build a standalone, hardware-free PiPER simulation submission ZIP."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LATEST = "bi_20261201_014847_lsmn8a3p"
RGB_DEMO = "bi_20261130_225852_ew1qeiqi"
RGB_START = 700
RGB_FRAMES = 120


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy(source, target):
    if not source.is_file():
        raise FileNotFoundError(f"Required submission input missing: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def build(out_dir, *, full=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
    with tempfile.TemporaryDirectory(prefix="hand2act-sim-build-") as tmp:
        label = "Hand2Act_submission" if full else "Hand2Act_simulation"
        bundle = Path(tmp) / label
        bundle.mkdir()
        for name in ("run_sim.py", "README.md", "requirements.txt", "requirements-tracking.txt", "TESTED_ENVIRONMENT.json"):
            copy(ROOT / "submission" / name, bundle / name)
        if full:
            for name in ("run_submission.py", "requirements-robot.txt", "requirements-test.txt"):
                copy(ROOT / "submission" / name, bundle / name)
            copy(ROOT / "submission" / "TESTED_FULL_ENVIRONMENT.json", bundle / "TESTED_ENVIRONMENT.json")
            copy(ROOT / "submission" / "README_FULL.md", bundle / "README.md")
            for path in sorted((ROOT / "tests").rglob("*.py")):
                copy(path, bundle / path.relative_to(ROOT))
            for name in ("piper_teleop.sh", "download_model.sh"):
                copy(ROOT / "scripts" / name, bundle / "scripts" / name)
            for name in ("README_STEREO.md",):
                copy(ROOT / name, bundle / "docs" / name)
            for name in ("PROJECT_GUIDE.md", "DEPTH_COMPARISON.md"):
                copy(ROOT / "docs" / name, bundle / "docs" / name)
            copy(ROOT / "README.md", bundle / "docs" / "ORIGINAL_README.md")
        copy(ROOT / "THIRD_PARTY_NOTICES.md", bundle / "THIRD_PARTY_NOTICES.md")
        copy(ROOT / "submission" / "LICENSE_APACHE_2_0.txt", bundle / "LICENSE_APACHE_2_0.txt")
        copy(ROOT / "assets" / "hand_landmarker.task", bundle / "assets" / "hand_landmarker.task")
        for path in sorted((ROOT / "handdata").rglob("*.py")):
            copy(path, bundle / path.relative_to(ROOT))
        for name in ("default.yaml", "mono_d415_demo.yaml", "mono_d415_piper.yaml", "bimanual_d415_piper.yaml"):
            copy(ROOT / "configs" / name, bundle / "configs" / name)
        if full:
            names = subprocess.check_output(["git", "ls-files", "--", "configs"], cwd=ROOT, text=True).splitlines()
            for name in names:
                copy(ROOT / name, bundle / name)
        for path in sorted((ROOT / "assets" / "piper").rglob("*")):
            if path.is_file() and not path.name.startswith("."):
                copy(path, bundle / path.relative_to(ROOT))
        copy(ROOT / "assets" / "demo_arm.xml", bundle / "assets" / "demo_arm.xml")
        latest = ROOT / "shared" / "bimanual" / LATEST
        for path in sorted(latest.iterdir()):
            if path.is_file():
                copy(path, bundle / "sample" / "latest" / path.name)
        src = ROOT / "shared" / "bimanual" / RGB_DEMO
        demo = bundle / "sample" / "rgb_demo"
        for name in ("session.json", "intrinsics_color.json", "hand_model_right.json", "hand_model_left.json",
                     "palm_plane_right.json", "palm_plane_left.json"):
            copy(src / name, demo / name)
        frames = [json.loads(x) for x in (src / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
        if len(frames) < RGB_START + RGB_FRAMES:
            raise ValueError("RGB demo is shorter than the selected interval")
        selected = [{k: v for k, v in frame.items() if not k.startswith("depth")}
                    for frame in frames[RGB_START:RGB_START + RGB_FRAMES]]
        for frame in selected:
            image = Path(frame["image"])
            if image.is_absolute() or ".." in image.parts:
                raise ValueError("Unsafe recorded image path")
            copy(src / image, demo / image)
        (demo / "frames.jsonl").write_text("".join(json.dumps(f) + "\n" for f in selected), encoding="utf-8")
        with np.load(src / "poses.npz", allow_pickle=False) as data:
            if any(len(data[k]) != len(frames) for k in data.files):
                raise ValueError("Unexpected non-frame NPZ array; inspect before slicing")
            np.savez_compressed(demo / "poses.npz", **{k: data[k][RGB_START:RGB_START + RGB_FRAMES] for k in data.files})
        session = json.loads((src / "session.json").read_text(encoding="utf-8"))
        intr = json.loads((src / "intrinsics_color.json").read_text(encoding="utf-8"))
        # Keep archived session metadata unchanged; selection.json explicitly scopes the copied frames.
        control = {"serial": session["serial"], "width": intr["width"], "height": intr["height"],
                   "intrinsics_K": intr["K"], "T_control_camera": session["T_control_camera"],
                   "note": "Archived fixed transform for this RGB replay; no new calibration or robot extrinsic"}
        (demo / "control_frame.json").write_text(json.dumps(control, indent=2), encoding="utf-8")
        selection = {"source_session": RGB_DEMO, "source_path": f"shared/bimanual/{RGB_DEMO}",
                     "start_frame_index": RGB_START, "end_frame_index_exclusive": RGB_START + RGB_FRAMES,
                     "frames": RGB_FRAMES, "source_poses_sha256": digest(src / "poses.npz"),
                     "note": "Contiguous excerpt; RGB PNG unchanged, NPZ frame arrays sliced without recomputation; depth paths omitted from frames.jsonl; archived session summary covers the full recording"}
        (demo / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
        manifest = {"source_commit": commit, "working_tree_had_changes": bool(dirty),
                    "scope": "simulation + explicit PiPER dry/live source" if full else "simulation only entry point; no real robot launch",
                    "latest_episode": LATEST,
                    "rgb_demo": selection, "sha256": {p.relative_to(bundle).as_posix(): digest(p)
                    for p in sorted(bundle.rglob("*")) if p.is_file()}}
        (bundle / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        # Exclusive creation, so repeated builds never replace a prior submission.
        stamp = time.strftime("%Y%m%d_%H%M%S")
        archive = out_dir / f"{label}_{stamp}.zip"
        suffix = 1
        while archive.exists():
            archive = out_dir / f"{label}_{stamp}_{suffix}.zip"
            suffix += 1
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(bundle.rglob("*")):
                if path.is_file():
                    z.write(path, path.relative_to(bundle.parent))
        print(json.dumps({"zip": str(archive), "bytes": archive.stat().st_size,
                          "files": len(manifest["sha256"]) + 1, "sha256": digest(archive)}, indent=2))
        return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist")
    build(parser.parse_args().out_dir.resolve())
