"""NERO / PiPER 양팔 MuJoCo 장면 생성 (재배포 가능한 파일만 사용): agx_arm_urdf(MIT) + 배치 숫자.

    python scripts/build_arm_scene.py --robot piper            # 저장소에 든 메쉬로 장면 다시 생성
    python scripts/build_arm_scene.py --robot nero --preview
    python scripts/build_arm_scene.py --robot piper --urdf-root ../agx_arm_urdf    # 원본에서 메쉬·URDF 다시 복사
    python scripts/build_arm_scene.py --robot piper --solve-home   # NERO 홈과 같은 손끝 pose 의 관절각을 IK 로 구해 출력

출력 (저장소에 포함, 출처와 라이선스는 assets/<robot>/README.md)
- assets/<robot>/agx_arm_urdf/       URDF·STL 메쉬·LICENSE (github.com/agilexrobotics/agx_arm_urdf, MIT)
- assets/<robot>/<robot>_dual.xml    양팔 장면 (테이블, 큐브, 머리 카메라, TCP site, 'home' 키프레임)

두 로봇 모두 팔 베이스 위치·테이블·큐브·카메라가 같음 (configs/nero_placement.json). PiPER 베이스는 앞(+x)을 봄.
build_wego_dual.py(라이선스 미명시 agx_arm_sim + WeGo CAD 필요)의 배치 결과에서 숫자만 옮겼고 CAD 메쉬는 포함하지 않음.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_wego_dual import ARM_KP, ARM_KV_RATIO, ROOT, add_home_key, add_tcp_site, build_scene  # noqa: E402

DARK, GRAY, GRIP = [0.05, 0.05, 0.06, 1], [0.78, 0.78, 0.79, 1], [0.13, 0.13, 0.14, 1]
GRIPPER_COLORS = {k: GRIP for k in ("flange_link", "gripper_base", "gripper_link1", "gripper_link2")}


@dataclass
class Robot:
    name: str
    urdfs: list
    kp: list                       # 관절 수 = len(kp)
    colors: dict
    home_pitch: float = 90.0       # 홈에서 그리퍼가 수평보다 아래를 향하는 각도 [deg]

    @property
    def dir(self) -> Path:
        return ROOT / "assets" / self.name

    @property
    def vendor(self) -> Path:
        return self.dir / "agx_arm_urdf"

    @property
    def xml(self) -> Path:
        return self.dir / f"{self.name}_dual.xml"

    @property
    def joints(self) -> list:
        return [f"joint{i + 1}" for i in range(len(self.kp))]

    @property
    def config(self) -> str:
        return f"configs/{self.name}_dual.yaml"


ROBOTS = {
    "nero": Robot("nero", ["nero_description.urdf", "nero_with_flange_description.xacro", "nero_with_gripper_description.xacro"],
                  ARM_KP, {"base_link": DARK, "link1": DARK, "link2": GRAY, "link3": DARK, "link4": GRAY, "link5": GRAY,
                           "link6": DARK, "link7": DARK, **GRIPPER_COLORS}),
    "piper": Robot("piper", ["piper_description.urdf", "piper_with_gripper_description.xacro"],
                   [1500, 1500, 1000, 1000, 300, 300], {"base_link": DARK, "link1": GRAY, "link2": GRAY, "link3": GRAY,
                                                        "link4": DARK, "link5": GRAY, "link6": DARK, **GRIPPER_COLORS},
                   home_pitch=60.0),       # 같은 위치에서 수직(90)은 joint5 ±70도 때문에 불가, 70도는 여유 11%
}


def copy_vendor(rb: Robot, urdf_root: Path) -> None:
    """원본 저장소에서 필요한 파일만 수정 없이 복사."""
    (rb.vendor / "meshes").mkdir(parents=True, exist_ok=True)
    for f in rb.urdfs:
        shutil.copy2(urdf_root / rb.name / "urdf" / f, rb.vendor / f)
    for d in (f"{rb.name}/meshes", "agx_gripper/meshes"):
        for f in sorted((urdf_root / d).glob("*.stl")):
            shutil.copy2(f, rb.vendor / "meshes" / f.name)
    shutil.copy2(urdf_root / "LICENSE", rb.vendor / "LICENSE")


def merged_urdf(rb: Robot) -> str:
    """세 파일을 xacro 없이 하나의 URDF 로. 가상 관절 'gripper'(질량 0)와 mimic 은 빼고 equality 로 대체."""
    robot = ET.Element("robot", name=rb.name)
    ET.SubElement(ET.SubElement(robot, "mujoco"), "compiler", meshdir="meshes", balanceinertia="true",
                  discardvisual="true", fusestatic="false", strippath="true")
    for f in rb.urdfs:
        for el in ET.fromstring((rb.vendor / f).read_text(encoding="utf-8")):
            if el.tag not in ("link", "joint") or el.get("name") in ("world", "gripper_link", "world_to_base_link", "gripper"):
                continue
            for tag in ("visual", "mimic"):                # visual 은 DAE 라 MuJoCo 가 못 읽음 → 같은 STL 을 사용
                for x in el.findall(tag):
                    el.remove(x)
            for m in el.iter("mesh"):
                m.set("filename", Path(m.get("filename")).name)
            robot.append(el)
    return ET.tostring(robot, encoding="unicode")


def load_arm_spec(rb: Robot) -> mujoco.MjSpec:
    tmp = rb.vendor / "_merged.urdf"
    tmp.write_text(merged_urdf(rb), encoding="utf-8")
    try:
        spec = mujoco.MjSpec.from_file(str(tmp))
    finally:
        tmp.unlink()
    for m in spec.meshes:
        m.file = f"agx_arm_urdf/meshes/{Path(m.file).name}"
    spec.meshdir, spec.modelfiledir = "", str(rb.dir)
    spec.strippath = False                                 # 켜져 있으면 메쉬 폴더 경로가 지워짐
    spec.compiler.discardvisual = False                    # 표시용(contype 0) geom 이 지워지지 않게
    spec.compiler.degree = False
    fingers = ("gripper_link1", "gripper_link2")
    for b in spec.bodies:
        if b.name != "world":
            b.gravcomp = 1.0
    for g in list(spec.geoms):
        name = g.parent.name
        g.rgba = rb.colors[name]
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
    for name in [*rb.joints, "gripper"]:
        joint = "gripper_joint1" if name == "gripper" else name
        a = spec.add_actuator(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                              ctrlrange=spec.joint(joint).range)
        kp = 40.0 if name == "gripper" else rb.kp[rb.joints.index(name)]
        a.set_to_position(kp=kp, kv=5.0 if name == "gripper" else ARM_KV_RATIO * kp)
        a.forcerange = [-10, 10] if name == "gripper" else [-100, 100]
    return spec


def add_gripper_tcp(spec: mujoco.MjSpec) -> None:
    """손가락 끝 사이(끝에서 1.5cm 안쪽) TCP: gripper_base 기준 z = 접근, y = 손가락이 열리는 방향."""
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    b = m.body("gripper_base").id
    R, p, tip = d.xmat[b].reshape(3, 3), d.xpos[b], -np.inf
    for gi in range(m.ngeom):
        if m.geom_group[gi] != 1 or m.body(m.geom_bodyid[gi]).name not in ("gripper_link1", "gripper_link2"):
            continue
        k = m.geom_dataid[gi]
        v = m.mesh_vert[m.mesh_vertadr[k]: m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        tip = max(tip, float(((v @ d.geom_xmat[gi].reshape(3, 3).T + d.geom_xpos[gi] - p) @ R)[:, 2].max()))
    spec.body("gripper_base").add_site(name="tcp", pos=[0, 0, tip - 0.015], size=[0.004] * 3, rgba=[1, 0.2, 0.2, 0.7], group=2)


def make_scene(rb: Robot) -> mujoco.MjSpec:
    info = json.loads((ROOT / "configs/nero_placement.json").read_text(encoding="utf-8"))
    arms = info["arms"]
    if rb.name != "nero":                                  # 위치는 NERO 와 같고, 베이스는 똑바로 앞(+x)을 보게
        arms = {s: {"base_pos": a["base_pos"], "base_quat": [1, 0, 0, 0]} for s, a in arms.items()}
    arm = load_arm_spec(rb)
    add_tcp_site(arm) if rb.name == "nero" else add_gripper_tcp(arm)
    scene = build_scene(arm, arms, [], info["head_camera_pos_rel_mount"], info["mount_lift"], None)
    scene.modelfiledir = str(rb.dir)
    if rb.name != "nero":
        scene.modelname = f"{rb.name}_dual"
    return scene


def solve_home(rb: Robot) -> None:
    """NERO 홈과 같은 TCP 위치 + home_pitch 방향의 해 중 관절 한계에서 가장 먼 것 (그리퍼는 대칭이라 180도 돌린 자세도 허용)."""
    sys.path.insert(0, str(ROOT))
    from handdata.config import load_config
    from handdata.robot.ik import DLSSolver
    from handdata.robot.kinematics import MjKinematics
    nero = mujoco.MjModel.from_xml_path(str(ROBOTS["nero"].xml))
    dn = mujoco.MjData(nero)
    mujoco.mj_resetDataKeyframe(nero, dn, nero.key("home").id)
    mujoco.mj_forward(nero, dn)
    model, ikc = make_scene(rb).compile(), load_config(ROOT / "configs/nero_dual.yaml").robot.ik
    for side in ("right", "left"):
        s = nero.site(f"{side}_tcp").id
        pos, a = dn.site_xpos[s].copy(), np.radians(rb.home_pitch)
        z, y = np.array([np.cos(a), 0, -np.sin(a)]), np.array([0, 1.0, 0])
        R0 = np.stack([np.cross(y, z), y, z], axis=1)
        kin = MjKinematics(None, [f"{side}_{j}" for j in rb.joints], f"{side}_tcp", model=model)
        sol, rng, best = DLSSolver(kin, ikc), np.random.default_rng(0), None
        for flip in (np.eye(3), np.diag([-1.0, -1, 1])):
            for _ in range(200):
                r = sol._descend(kin.lower + rng.random(kin.ndof) * (kin.upper - kin.lower), pos, R0 @ flip, 400)
                if r.converged:
                    u = (r.q - kin.lower) / (kin.upper - kin.lower)
                    mg = float(np.min(np.minimum(u, 1 - u)))
                    if best is None or mg > best[0]:
                        best = (mg, r.q, r.pos_err, r.ori_err)
        if best is None:
            print(f"{side}: 해 없음 (목표 {pos.round(3)})")
        else:
            print(f"{side}: home_q {np.round(best[1], 4).tolist()}  관절 여유 {best[0] * 100:.0f}%  "
                  f"오차 {best[2] * 1000:.2f}mm {np.degrees(best[3]):.2f}deg")


def preview(rb: Robot) -> None:
    import cv2
    m = mujoco.MjModel.from_xml_path(str(rb.xml))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 480, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (0.15, 0, 0.92), 1.6, 160, -20
    r.update_scene(d, cam)
    a = r.render()[:, :, ::-1].copy()
    r.update_scene(d, "head")
    cv2.imencode(".png", np.hstack([a, r.render()[:, :, ::-1]]))[1].tofile(rb.dir / f"{rb.name}_preview.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot", required=True, choices=sorted(ROBOTS))
    p.add_argument("--urdf-root", default=None, help="agx_arm_urdf clone 경로 (주면 메쉬·URDF 를 다시 복사)")
    p.add_argument("--solve-home", action="store_true")
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    rb = ROBOTS[a.robot]
    if a.urdf_root:
        copy_vendor(rb, Path(a.urdf_root))
    if a.solve_home:
        return solve_home(rb)
    scene = make_scene(rb)
    add_home_key(scene, rb.config)
    m = scene.compile()
    rb.xml.write_text(scene.to_xml(), encoding="utf-8")
    m2 = mujoco.MjModel.from_xml_path(str(rb.xml))
    assert (m2.nq, m2.nu, m2.neq) == (m.nq, m.nu, m.neq)
    print(f"{rb.xml.relative_to(ROOT)}: nq={m2.nq} nu={m2.nu} neq={m2.neq}")
    if a.preview:
        preview(rb)


if __name__ == "__main__":
    main()
