"""Build a NERO single-arm simulation without the missing WeGo CAD.

python -m scripts.build_nero_single --nero-dir <agx_arm_sim/mujoco/agilex_arm/agilex_nero>
Output is ignored and must not already exist. The nominal base is not a measured
WeGo mount or camera-to-robot calibration. No physical robot is accessed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from handdata.config import load_config
from handdata.robot.kinematics import MjKinematics
from scripts.build_wego_dual import ROOT, SCENE, add_tcp_site, load_arm_spec


def build(nero_dir: Path, out_dir: Path, source_commit: str | None = None):
    nero_dir, out_dir = nero_dir.resolve(), out_dir.resolve()
    source_xml = nero_dir / "nero.xml"
    if not source_xml.is_file():
        raise FileNotFoundError(source_xml)
    out_dir.mkdir(parents=True, exist_ok=False)
    arm = load_arm_spec(nero_dir, out_dir)
    tip = add_tcp_site(arm)
    scene = mujoco.MjSpec.from_string(SCENE)
    scene.modelfiledir = str(out_dir)
    # An assumed tabletop/base for single-arm visualization, independent of CAD.
    scene.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX,
                             pos=[0.30, 0, 0.375], size=[0.5, 0.6, 0.375], material="table")
    frame = scene.worldbody.add_frame(pos=[0, 0, 0.75], quat=[0, 0, 0, 1])
    scene.attach(arm, prefix="right_", frame=frame)
    cfg = load_config(ROOT / "configs/mono_d415_nero.yaml")
    model = scene.compile()
    data = mujoco.MjData(model)
    acfg = cfg.arms.right
    kin = MjKinematics(None, acfg.joints, acfg.ee_site, model=model)
    home = np.asarray(acfg.home_q)
    if not np.all((kin.lower < home) & (home < kin.upper)):
        raise ValueError("NERO home is outside the source model joint limits")
    pos, rot = kin.fk(home)
    if not (np.allclose(pos, [.35, 0, .9], atol=.002) and
            np.allclose(rot, np.diag([-1., 1., -1.]), atol=.02)):
        raise ValueError("NERO source model does not match the validated TCP/home")
    data.qpos[kin.qpos_adr] = home
    for joint, q in zip(acfg.joints, home):
        data.ctrl[model.actuator(joint).id] = q
    for joint in acfg.gripper_joints:
        lo, hi = model.joint(joint).range
        data.qpos[model.joint(joint).qposadr[0]] = .03 * np.sign(hi if abs(hi) >= abs(lo) else lo)
    data.ctrl[model.actuator("right_gripper").id] = .03
    scene.add_key(name="home", qpos=data.qpos, ctrl=data.ctrl)
    xml = out_dir / "nero_single.xml"
    xml.write_text(scene.to_xml(), encoding="utf-8")
    check = mujoco.MjModel.from_xml_path(str(xml))
    if (check.nq, check.nu) != (model.nq, model.nu):
        raise ValueError("serialized NERO scene dimensions changed")
    report = {"source": str(nero_dir), "source_url": "https://github.com/agilexrobotics/agx_arm_sim",
              "source_commit": source_commit,
              "source_xml_sha256": hashlib.sha256(source_xml.read_bytes()).hexdigest(),
              "scene": str(xml), "nq": check.nq, "nu": check.nu,
              "home_tcp_m": pos.tolist(), "tcp_from_link7_x_m": tip - .015,
              "base_note": "Assumed single-arm base: z=0.75m, yaw=pi; not WeGo CAD or measured robot calibration",
              "mode": "kinematic simulation; no physical robot"}
    (out_dir / "provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nero-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "assets/nero/single")
    parser.add_argument("--source-commit")
    args = parser.parse_args()
    print(json.dumps(build(args.nero_dir, args.out, args.source_commit), indent=2))


if __name__ == "__main__":
    main()
