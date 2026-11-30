"""NERO 양팔 MuJoCo 장면 생성 (재배포 가능한 파일만 사용): agx_arm_urdf(MIT) + configs/nero_placement.json.

    python scripts/build_nero_scene.py                       # 저장소에 든 메쉬로 nero_dual.xml 다시 생성
    python scripts/build_nero_scene.py --urdf-root ../agx_arm_urdf   # 원본에서 메쉬·URDF 를 다시 복사

출력 (저장소에 포함, 출처와 라이선스는 assets/nero/README.md)
- assets/nero/agx_arm_urdf/   URDF·STL 메쉬·LICENSE (github.com/agilexrobotics/agx_arm_urdf, MIT)
- assets/nero/nero_dual.xml   양팔 장면 (테이블, 큐브, 머리 카메라, TCP site, 'home' 키프레임)
- assets/nero/nero_preview.png 홈 자세 렌더 (--preview)

build_wego_dual.py(라이선스 미명시 agx_arm_sim + WeGo CAD 필요)와 같은 배치·게인·이름을 쓰므로 config 는 공용.
팔 배치 숫자는 그 스크립트의 정합 결과를 옮긴 것. CAD 메쉬는 포함하지 않음.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_wego_dual import ARM_JOINTS, ARM_KP, ARM_KV_RATIO, OUT, ROOT, add_home_key, add_tcp_site, build_scene  # noqa: E402

VENDOR = OUT / "agx_arm_urdf"
URDFS = ["nero_description.urdf", "nero_with_flange_description.xacro", "nero_with_gripper_description.xacro"]
DARK, GRAY, GRIP = [0.05, 0.05, 0.06, 1], [0.78, 0.78, 0.79, 1], [0.13, 0.13, 0.14, 1]
COLORS = {"base_link": DARK, "link1": DARK, "link2": GRAY, "link3": DARK, "link4": GRAY, "link5": GRAY, "link6": DARK,
          "link7": DARK, "flange_link": GRIP, "gripper_base": GRIP, "gripper_link1": GRIP, "gripper_link2": GRIP}


def vendor(urdf_root: Path) -> None:
    """원본 저장소에서 필요한 파일만 수정 없이 복사."""
    (VENDOR / "meshes").mkdir(parents=True, exist_ok=True)
    for f in URDFS:
        shutil.copy2(urdf_root / "nero/urdf" / f, VENDOR / f)
    for d in ("nero/meshes", "agx_gripper/meshes"):
        for f in sorted((urdf_root / d).glob("*.stl")):
            shutil.copy2(f, VENDOR / "meshes" / f.name)
    shutil.copy2(urdf_root / "LICENSE", VENDOR / "LICENSE")


def merged_urdf() -> str:
    """세 파일을 xacro 없이 하나의 URDF 로. 가상 관절 'gripper'(질량 0)와 mimic 은 빼고 equality 로 대체."""
    robot = ET.Element("robot", name="nero")
    ET.SubElement(ET.SubElement(robot, "mujoco"), "compiler", meshdir="meshes", balanceinertia="true",
                  discardvisual="true", fusestatic="false", strippath="true")
    for f in URDFS:
        for el in ET.fromstring((VENDOR / f).read_text(encoding="utf-8")):
            if el.tag not in ("link", "joint") or el.get("name") in ("world", "gripper_link", "world_to_base_link", "gripper"):
                continue
            for tag in ("visual", "mimic"):                # visual 은 DAE 라 MuJoCo 가 못 읽음 → 같은 STL 을 사용
                for x in el.findall(tag):
                    el.remove(x)
            for m in el.iter("mesh"):
                m.set("filename", Path(m.get("filename")).name)
            robot.append(el)
    return ET.tostring(robot, encoding="unicode")


def load_arm_spec() -> mujoco.MjSpec:
    tmp = VENDOR / "_merged.urdf"
    tmp.write_text(merged_urdf(), encoding="utf-8")
    try:
        spec = mujoco.MjSpec.from_file(str(tmp))
    finally:
        tmp.unlink()
    for m in spec.meshes:
        m.file = f"agx_arm_urdf/meshes/{Path(m.file).name}"
    spec.meshdir, spec.modelfiledir = "", str(OUT)
    spec.strippath = False                                 # 켜져 있으면 메쉬 폴더 경로가 지워짐
    spec.compiler.discardvisual = False                    # 표시용(contype 0) geom 이 지워지지 않게
    spec.compiler.degree = False
    fingers = ("gripper_link1", "gripper_link2")
    for b in spec.bodies:
        if b.name != "world":
            b.gravcomp = 1.0
    for g in list(spec.geoms):
        name = g.parent.name
        g.rgba = COLORS[name]
        g.group, g.contype, g.conaffinity = 1, 0, 0
        g.mass = 0
        if name in fingers:                                # 물체 집기용 충돌 geom
            g.parent.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=g.meshname, pos=g.pos, quat=g.quat, group=3,
                              rgba=[0, 0, 0, 0], condim=4, friction=[1.5, 0.02, 0.001], mass=0)
    for j in spec.joints:
        grip = j.name.startswith("gripper")
        j.armature, j.frictionloss = 0.005, 0.0 if grip else 0.3
        j.actfrcrange = [-10, 10] if grip else [-100, 100]
    eq = spec.add_equality(name1="gripper_joint2", name2="gripper_joint1", type=mujoco.mjtEq.mjEQ_JOINT,
                           objtype=mujoco.mjtObj.mjOBJ_JOINT)
    eq.data[:5] = [0, -1, 0, 0, 0]
    for name in [*ARM_JOINTS, "gripper"]:
        joint = "gripper_joint1" if name == "gripper" else name
        a = spec.add_actuator(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                              ctrlrange=spec.joint(joint).range)
        kp = 40.0 if name == "gripper" else ARM_KP[ARM_JOINTS.index(name)]
        a.set_to_position(kp=kp, kv=5.0 if name == "gripper" else ARM_KV_RATIO * kp)
        a.forcerange = [-10, 10] if name == "gripper" else [-100, 100]
    return spec


def preview(path: Path) -> None:
    import cv2
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 480, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (0.15, 0, 0.92), 1.6, 160, -20
    r.update_scene(d, cam)
    a = r.render()[:, :, ::-1].copy()
    r.update_scene(d, "head")
    cv2.imencode(".png", np.hstack([a, r.render()[:, :, ::-1]]))[1].tofile(OUT / "nero_preview.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--urdf-root", default=None, help="agx_arm_urdf clone 경로 (주면 메쉬·URDF 를 다시 복사)")
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    if a.urdf_root:
        vendor(Path(a.urdf_root))
    info = json.loads((ROOT / "configs/nero_placement.json").read_text(encoding="utf-8"))
    arm = load_arm_spec()
    add_tcp_site(arm)
    scene = build_scene(arm, info["arms"], [], info["head_camera_pos_rel_mount"], info["mount_lift"], None)
    add_home_key(scene)
    m = scene.compile()
    out = OUT / "nero_dual.xml"
    out.write_text(scene.to_xml(), encoding="utf-8")
    m2 = mujoco.MjModel.from_xml_path(str(out))
    assert (m2.nq, m2.nu, m2.neq) == (m.nq, m.nu, m.neq)
    print(f"{out.relative_to(ROOT)}: nq={m2.nq} nu={m2.nu} neq={m2.neq}")
    if a.preview:
        preview(out)


if __name__ == "__main__":
    main()
