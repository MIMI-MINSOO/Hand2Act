"""[재생] mono_palm.npz 의 EE pose + gripper 를 MuJoCo mocap body 로 replay.

    python -m handdata.apps.mono_replay data/mono/run1
    python -m handdata.apps.mono_replay data/mono/run1 --mjcf assets/nero/nero_dual.xml --loop

장면의 mocap body(기본 'target')에 좌표축과 두 손가락을 붙여 자세·개폐를 표시. 로봇 관절은 움직이지 않음.
invalid 프레임은 마지막 유효 pose 를 유지하고 손가락을 빨갛게 표시. MuJoCo world = 로봇 base 로 가정.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

from ..config import add_config_args, load_config

JAW_OPEN = 0.05                # [m] 손가락 하나당 최대 이동


def load_run(path) -> dict:
    p = Path(path)
    z = np.load(p / "mono_palm.npz" if p.is_dir() else p)
    return {k: z[k] for k in ("t", "valid", "action")}


def build_model(mjcf, body: str = "target") -> mujoco.MjModel:
    """mocap body 에 tool 축(x 빨강, y 초록, z 파랑)과 y 방향으로 벌어지는 손가락 geom 을 붙인 모델."""
    spec = mujoco.MjSpec.from_file(str(mjcf))
    b = spec.body(body)
    if b is None or not b.mocap:
        raise ValueError(f"mocap body '{body}' 가 없음: {mjcf}")
    for k, name in enumerate("xyz"):
        end = np.zeros(3)
        end[k] = 0.08
        rgba = np.r_[np.eye(3)[k], 1.0]
        b.add_geom(name=f"replay_axis_{name}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, *end],
                   size=[0.003, 0, 0], rgba=rgba, contype=0, conaffinity=0)
    for s in (-1, 1):
        b.add_geom(name=f"replay_jaw_{'l' if s < 0 else 'r'}", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[0.008, 0.004, 0.03], pos=[0, s * JAW_OPEN, -0.02], rgba=[0.2, 0.8, 0.4, 1],
                   contype=0, conaffinity=0)
    return spec.compile()


def apply_frame(model, data, body: str, action, valid: bool) -> None:
    """action = [pos m, quat wxyz, gripper]. invalid 면 pose 유지."""
    jaws = [model.geom("replay_jaw_l").id, model.geom("replay_jaw_r").id]
    if valid:
        mid = model.body(body).mocapid[0]
        data.mocap_pos[mid] = action[:3]
        data.mocap_quat[mid] = action[3:7]
        for g, s in zip(jaws, (-1, 1)):
            model.geom_pos[g][1] = s * (0.004 + float(action[7]) * JAW_OPEN)
    for g in jaws:
        model.geom_rgba[g] = [0.2, 0.8, 0.4, 1] if valid else [0.9, 0.2, 0.2, 1]
    mujoco.mj_forward(model, data)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.set_defaults(config="configs/mono_palm.yaml")
    p.add_argument("run", help="mono_run / mono_live 출력 폴더 또는 npz")
    p.add_argument("--mjcf", default=None)
    p.add_argument("--body", default=None)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--loop", action="store_true")
    p.add_argument("--headless", action="store_true", help="창 없이 전체 프레임을 한 번 적용하고 궤적만 출력")
    a = p.parse_args()

    cfg = load_config(a.config, a.set)
    run = load_run(a.run)
    body = a.body or cfg.replay.body
    model = build_model(cfg.resolve(a.mjcf or cfg.replay.mjcf), body)
    data = mujoco.MjData(model)
    v = run["valid"].astype(bool)
    print(f"{len(v)} frames, 유효 {v.sum()}")
    if v.any():
        pos = run["action"][v, :3]
        print(f"EE 범위 [m] min {pos.min(0).round(3)}  max {pos.max(0).round(3)}")
        apply_frame(model, data, body, run["action"][np.argmax(v)], True)
    if a.headless:
        for act, ok in zip(run["action"], v):
            apply_frame(model, data, body, act, bool(ok))
        return
    from mujoco import viewer as mj_viewer
    with mj_viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            t0 = time.perf_counter()
            for t, act, ok in zip(run["t"], run["action"], v):
                with viewer.lock():
                    apply_frame(model, data, body, act, bool(ok))
                viewer.sync()
                time.sleep(max(0.0, (t - run["t"][0]) / a.speed - (time.perf_counter() - t0)))
                if not viewer.is_running():
                    return
            if not a.loop:
                while viewer.is_running():
                    time.sleep(0.05)


if __name__ == "__main__":
    main()
