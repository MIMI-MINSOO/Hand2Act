"""실제 PiPER 읽기 전용 점검: CAN 피드백, 상태, 관절각, 그리고 시뮬 FK 와 컨트롤러 끝점 비교.

    .venv/bin/python -m handdata.apps.piper_check --can can_slave

아무 CAN 프레임도 보내지 않는다 (ConnectPort(piper_init=False), enable·명령 없음).
- 컨트롤러 끝점(GetArmEndPoseMsgs, base 기준 mm)과 같은 관절각의 시뮬 FK(right_link6) 차이로
  시뮬 모델과 실제 로봇의 관절 0점·방향이 맞는지 확인한다. 회전은 오일러 규약이 확인되지 않아
  위치만 비교한다. 1 cm 안팎이면 정상(모델 버전 차이), 수 cm 이상이면 관절 규약을 의심.
"""

from __future__ import annotations

import argparse
import json
import time

import mujoco
import numpy as np

from ..config import add_config_args, load_config
from ..robot.kinematics import MjKinematics
from ..robot.piper_real import (ARM_STATUS_NAMES, CTRL_MODE_NAMES, SDK_JOINT_LIMITS_DEG, SdkPiper, driver_text,
                                TcpWorkspace, robot_config)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.set_defaults(config="configs/mono_d415_piper_real.yaml")
    p.add_argument("--can", help="CAN interface (default robot_real.can)")
    p.add_argument("--seconds", type=float, default=2.0)
    a = p.parse_args(argv)
    cfg = load_config(a.config, a.set)
    rcfg = robot_config(cfg)
    can = a.can or rcfg["can"]

    drv = SdkPiper(can)
    drv.connect(send_init=False)
    try:
        t0, states = time.monotonic(), []
        while time.monotonic() - t0 < a.seconds:
            st = drv.read()
            if st is not None:
                states.append(st)
            time.sleep(0.02)
        fps = drv.can_fps()
        foreign = drv.foreign_command_hz()
        drivers = drv.driver_report()
    finally:
        drv.close()
    if not states:
        raise SystemExit(f"{can}: {a.seconds:.0f} s 동안 피드백 없음 → 로봇 전원, CAN 이름(`ip -br link show type can`), "
                         "bitrate 1M 확인")

    st = states[-1]
    q = np.stack([s.q_deg for s in states])
    arm = cfg.arms[rcfg["arm"]]
    model = mujoco.MjModel.from_xml_path(str(cfg.resolve(cfg.robot.mjcf)))
    kin = MjKinematics(None, arm.joints, arm.ee_site, model=model)
    ws = TcpWorkspace(model, rcfg["base_body"], rcfg["workspace_base"])
    _, tcp_base = ws.check(kin, np.radians(st.q_deg))
    data = mujoco.MjData(model)
    data.qpos[kin.qpos_adr] = np.radians(st.q_deg)
    mujoco.mj_kinematics(model, data)
    link6 = ws.to_base(data.xpos[model.body(arm.joints[-1].replace("joint6", "link6")).id])
    ctrl_xyz_m = st.end_pose[:3] / 1000.0
    inside = (q[-1] >= SDK_JOINT_LIMITS_DEG[:, 0]) & (q[-1] <= SDK_JOINT_LIMITS_DEG[:, 1])
    report = {
        "can": can, "can_fps": fps, "samples": len(states),
        "other_program_joint_command_hz": foreign,      # 0 이어야 함 (다른 프로그램이 조종 중이면 > 0)
        "drivers": driver_text(drivers),                # enable 전에는 전부 OFF, ERR 가 없어야 함
        "arm_status": ARM_STATUS_NAMES.get(st.arm_status, st.arm_status),
        "ctrl_mode": CTRL_MODE_NAMES.get(st.ctrl_mode, st.ctrl_mode),
        "motors_enabled": st.motors_enabled,
        "q_deg": np.round(st.q_deg, 3).tolist(), "q_std_deg": np.round(q.std(0), 3).tolist(),
        "q_inside_sdk_limits": inside.tolist(), "gripper_mm": round(st.gripper_mm, 2),
        "controller_end_pose_mm_deg": np.round(st.end_pose, 2).tolist(),
        "sim_link6_base_m": np.round(link6, 4).tolist(), "sim_tcp_base_m": np.round(tcp_base, 4).tolist(),
        "controller_vs_sim_link6_mm": round(float(np.linalg.norm(ctrl_xyz_m - link6) * 1000), 1),
        "controller_vs_sim_tcp_mm": round(float(np.linalg.norm(ctrl_xyz_m - tcp_base) * 1000), 1),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    d = min(report["controller_vs_sim_link6_mm"], report["controller_vs_sim_tcp_mm"])
    print(f"\n시뮬 FK 와 컨트롤러 끝점 위치 차이: link6 {report['controller_vs_sim_link6_mm']} mm, "
          f"TCP {report['controller_vs_sim_tcp_mm']} mm → "
          + ("관절 규약 일치로 보임" if d < 25 else "차이가 큼: 관절 0점/방향 또는 끝점 기준(TCP offset) 확인 필요"))
    bad = [i for i, m in enumerate(drivers["motors"], 1) if m["error"]] if drivers else []
    if bad or (drivers and drivers["gripper"]["error"]):
        print(f"\n⚠ 드라이버 오류: {driver_text(drivers)}\n  모터 오류가 있으면 live 를 시작하지 않습니다. "
              "팔을 받친 채 팔 전원을 껐다 켜고 다시 check 하세요. 계속되면 손목 쪽 케이블·커넥터 확인.")
    else:
        print(f"드라이버: {driver_text(drivers)} → 오류 없음")
    return report


if __name__ == "__main__":
    main()
