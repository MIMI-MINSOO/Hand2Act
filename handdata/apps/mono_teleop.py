"""[teleop] 카메라 1대 손바닥 PnP → MuJoCo 로봇(PiPER 기본, NERO 선택) 실시간 조종 (상대 매핑). 보드 캘리브레이션 불필요.

    python -m handdata.apps.mono_teleop                                    # D435i + PiPER (공장 intrinsic 을 기기에서 읽음)
    python -m handdata.apps.mono_teleop --robot-config configs/nero_dual.yaml    # NERO 로
    python -m handdata.apps.mono_teleop --source webcam --camera 0         # 일반 웹캠 (mono_intrinsics.json 또는 화각 근사)
    python -m handdata.apps.mono_teleop --source video --camera x.mp4 --headless

상대 매핑이라 손을 처음 잡은 순간을 기준으로 '움직인 만큼'만 로봇에 적용 → T_cam_world(extrinsic) 가 필요 없음.
필요한 건 카메라 축이 로봇의 앞/왼쪽/위 중 어디인지뿐: '아래'는 D435i IMU, '앞'은 --view 또는 f 키로 정함.
템플릿: calib/hand_template.json 이 있으면 사용, 없으면 시작할 때 손을 펴고 있으면 즉석 생성 (--wrist-middle-mm).

키 (카메라 창): space 기준 다시 잡기 · h 홈 · f 앞 방향 지정(f → 손을 앞으로 15cm 밀고 → f)
               t PnP 방법 전환(iterative ↔ ippe+track) · r 기록 · k 템플릿 다시 · q 종료
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from ..config import add_config_args, load_config
from ..core.camera import Intrinsics
from ..core.geometry import apply_T, make_T, normalize
from ..core.landmarks import PALM
from ..core.lifting import hand_points_in_palm_frame
from ..core.palm_template import PalmTemplate, template_from_plane
from ..core.tracker import HandTracker
from ..core.video import FrameSource
from ..mono_pipeline import MonoPalmPipeline
from ..viz_mono import draw_mono
from .quicktest import approx_intrinsics
from .teleop import ArmTeleop, Recorder, SimScene

# 카메라에서 본 로봇 '앞' 방향. 화면 위쪽과 시선 방향을 함께 써서 카메라가 기울어도 됨
VIEW_FORWARD = {"ego": np.array([0.0, -1, 1]), "front": np.array([0.0, 1, -1])}
METHODS = [("iterative", "auto"), ("ippe", "track")]


def base_from_camera(down_cam, forward_cam) -> np.ndarray:
    """카메라 좌표의 '아래'·'앞' → R_base_cam (base: x 앞, y 왼쪽, z 위)."""
    z = -normalize(np.asarray(down_cam, float))
    f = np.asarray(forward_cam, float)
    x = f - (f @ z) * z
    if np.linalg.norm(x) < 1e-3 * np.linalg.norm(f):
        raise ValueError("'앞' 방향이 수직이라 정할 수 없음")
    x = normalize(x)
    return np.stack([x, np.cross(z, x), z])


class QuickTemplate:
    """MediaPipe world landmark 형상(중앙값)을 자로 잰 손목–중지뿌리 길이로 맞춘 임시 템플릿.

    오검출로 만들어지지 않게: 손이 충분히 크고(60px), 연속 n 프레임 모양이 안정적이고, 손바닥 비율이 정상일 때만 완성.
    """

    MIN_PX, MAX_STD_MM, RATIO = 60.0, 5.0, (0.45, 1.1)

    def __init__(self, side: str, wrist_middle_mm: float, n: int = 30):
        self.side, self.length, self.n, self.obs, self.why = side, wrist_middle_mm, n, [], ""

    def miss(self):
        """손이 안 보인 프레임: 연속성이 끊겼으므로 처음부터."""
        self.obs, self.why = [], "no hand"

    def add(self, det) -> PalmTemplate | None:
        if np.linalg.norm(det.uv[PALM[2]] - det.uv[PALM[0]]) < self.MIN_PX:
            self.obs, self.why = [], "hand too small / edge-on"
            return None
        P = hand_points_in_palm_frame(det.world, self.side)[PALM] * np.array([1, 1, 0])
        self.obs = (self.obs + [P * self.length / max(np.linalg.norm(P[2] - P[0]), 1e-9)])[-self.n:]
        if len(self.obs) < self.n:
            return None
        A = np.array(self.obs)
        std = float(np.linalg.norm(A - np.median(A, 0), axis=2).mean(0).max())
        P = np.median(A, 0)
        P *= self.length / np.linalg.norm(P[2] - P[0])
        ratio = np.linalg.norm(P[1] - P[4]) / self.length
        if std > self.MAX_STD_MM or not self.RATIO[0] <= ratio <= self.RATIO[1]:
            self.why = f"unstable {std:.1f}mm" if std > self.MAX_STD_MM else f"palm ratio {ratio:.2f}"
            return None
        return template_from_plane(P, self.side, {"method": "quick_ruler", "wrist_middle_mm": self.length})


class MonoTeleop:
    """한 프레임: 손 검출 → PnP → 손바닥 중심 pose(m) → 팔 갱신. 필터는 ArmTeleop 의 One Euro 하나만 사용."""

    def __init__(self, cfg, robot_cfg, intr, template, arm: ArmTeleop, R_bc):
        cfg = _with(cfg, smoothing="none")
        self.pipe = MonoPalmPipeline(cfg, intr, np.eye(4), template)
        self.arm, self.R_bc, self.tcfg = arm, R_bc, robot_cfg.teleop
        self.center = template.points.mean(0)
        self.T_ref = None

    def process(self, t, det):
        r = self.pipe.process(t, det)
        if not r.valid:
            return r, "hold"
        # 손목 대신 손바닥 중심을 위치 기준으로: 회전 노이즈가 위치로 번지는 것을 줄임
        p = apply_T(r.T_cam_hand, self.center[None])[0] / 1000.0
        self.T_ref = make_T(r.T_cam_hand[:3, :3], p)
        return r, self.arm.update(t, self.T_ref, r.gripper, self.R_bc, self.tcfg)

    def toggle_method(self):
        p = self.pipe.pnp
        i = (METHODS.index((p.method, p.selection)) + 1) % len(METHODS) if (p.method, p.selection) in METHODS else 0
        p.method, p.selection = METHODS[i]
        self.pipe.reset()
        self.arm.reanchor()


def _with(cfg, smoothing):
    import copy
    c = copy.deepcopy(cfg)
    c.mono.smoothing["type"] = smoothing
    return c


class HeadlessSim:
    def __init__(self, cfg):
        import mujoco
        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(cfg.resolve(cfg.robot.mjcf)))
        self.data = mujoco.MjData(self.model)
        self.arms = {s: ArmTeleop(cfg, self.model, s, cfg.arms[s]) for s in cfg.arms}
        self.step()

    def step(self):
        for a in self.arms.values():
            a.write(self.data, physics=False)
        self.mj.mj_forward(self.model, self.data)

    running = True

    def close(self):
        pass


def open_source(a, cfg):
    """→ (프레임 소스, Intrinsics 또는 None, '아래' 방향, 설명)."""
    tilt = np.radians(a.tilt_deg)
    down = np.array([0.0, np.cos(tilt), np.sin(tilt)])
    if a.source == "realsense":
        from ..core.realsense_mono import RealSenseColor, read_gravity
        src = RealSenseColor(a.serial, a.width, a.height, 30, a.exposure_ms)
        g = None if a.no_imu else read_gravity(src.serial)
        if src.info["usb"].startswith("2"):
            print("주의: USB 2 로 연결됨 → USB 3 케이블/포트 권장")
        how = "--tilt-deg" if g is None else f"IMU (시선이 수평보다 {np.degrees(np.arcsin(g[2])):.0f}도 아래)"
        return src, None, down if g is None else g, how
    src = FrameSource(a.camera, width=a.width, height=a.height)
    return src, None, down, "--tilt-deg"


def load_intrinsics(src, frame, a, cfg):
    h, w = frame.shape[:2]
    if hasattr(src, "intrinsics"):
        return src.intrinsics(), "D435i 공장 intrinsic"
    p = cfg.resolve(cfg.mono.paths.intrinsics)
    if p.exists():
        intr = Intrinsics.load(p)
        if (intr.width, intr.height) == (w, h):
            return intr, p.name
    return approx_intrinsics(w, h, a.hfov), f"근사 K (화각 {a.hfov:.0f}도 가정)"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.set_defaults(config="configs/mono_palm.yaml")
    p.add_argument("--robot-config", default="configs/piper_dual.yaml",
                   help="조종할 로봇: configs/piper_dual.yaml (기본) | configs/nero_dual.yaml")
    p.add_argument("--arm", default=None, choices=["right", "left"], help="조종할 팔 (기본: hand.side 와 같은 쪽)")
    p.add_argument("--source", default="realsense", choices=["realsense", "webcam", "video"])
    p.add_argument("--camera", default="0", help="webcam 인덱스 또는 영상 파일")
    p.add_argument("--serial", default=None)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--exposure-ms", type=float, default=None, help="RealSense 노출 고정 (기본 자동)")
    p.add_argument("--hfov", type=float, default=65.0, help="intrinsic 이 없을 때 가로 화각 [deg]")
    p.add_argument("--view", default="ego", choices=sorted(VIEW_FORWARD),
                   help="ego: 카메라가 내 쪽에서 작업면을 봄 / front: 맞은편에서 나를 봄. f 키로 다시 지정 가능")
    p.add_argument("--tilt-deg", type=float, default=0.0, help="IMU 가 없을 때 카메라가 아래로 기운 각도")
    p.add_argument("--no-imu", action="store_true")
    p.add_argument("--wrist-middle-mm", type=float, default=90.0, help="즉석 템플릿용 손목–가운뎃손가락 뿌리 길이")
    p.add_argument("--quick-template", action="store_true", help="저장된 템플릿이 있어도 즉석 생성")
    p.add_argument("--kinematic", action="store_true", help="물리 없이 관절값만 표시")
    p.add_argument("--headless", action="store_true", help="창 없이 실행 (영상 파일 확인용)")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--out", default="data/teleop")
    a = p.parse_args()

    cfg, rcfg = load_config(a.config, a.set), load_config(a.robot_config)
    side = cfg.hand.side
    arm_name = a.arm or side
    src, _, down, how_down = open_source(a, cfg)
    R_bc = base_from_camera(down, VIEW_FORWARD[a.view])
    print(f"'아래' 방향: {how_down},  '앞' 방향: --view {a.view}")
    tpath = cfg.resolve(cfg.mono.paths.template)
    template = PalmTemplate.load(tpath) if tpath.exists() and not a.quick_template else None
    quick = QuickTemplate(side, a.wrist_middle_mm)
    sim = HeadlessSim(rcfg) if a.headless else SimScene(rcfg, [arm_name], physics=not a.kinematic)
    arm = sim.arms[arm_name]
    tele, intr, rec, f_start, count, times, n = None, None, None, None, {}, [], 0
    if template is None:
        print("손을 펴서 카메라에 잘 보이게 1~2초 들고 있으세요 (템플릿 즉석 생성)")
    try:
        with HandTracker.from_config(cfg) as tracker, src:
            for frame, t, _ in src:
                n += 1
                tic = time.perf_counter()
                if intr is None:
                    intr, how = load_intrinsics(src, frame, a, cfg)
                    print(f"영상 {frame.shape[1]}x{frame.shape[0]}, {how}: fx {intr.K[0, 0]:.1f} fy {intr.K[1, 1]:.1f}")
                det = tracker.detect(frame, t)
                vis, status = frame, "template"
                if template is None:
                    if det is None:
                        quick.miss()
                    else:
                        template = quick.add(det)
                        if template is not None:
                            print(f"템플릿 생성: 손바닥 폭 {np.linalg.norm(template.points[1] - template.points[4]):.0f} mm")
                    lines = [f"[TEMPLATE] open hand and hold  {len(quick.obs)}/{quick.n}  {quick.why}"]
                else:
                    if tele is None:
                        tele = MonoTeleop(cfg, rcfg, intr, template, arm, R_bc)
                    r, status = tele.process(t, det)
                    count[status] = count.get(status, 0) + 1
                    vis = frame if a.headless else draw_mono(frame, intr, r, template)
                    pnp = tele.pipe.pnp
                    lines = [f"{pnp.method}+{pnp.selection}  {status}"
                             + ("" if arm.ik is None else f"  IK {'ok' if arm.ik.converged else 'x'} {arm.ik.pos_err * 1000:.0f}mm")]
                sim.step()
                if rec is not None:
                    rec.add()
                times.append(time.perf_counter() - tic)
                if a.max_frames and n >= a.max_frames:
                    break
                if a.headless:
                    continue
                lines.append(f"{1 / max(np.median(times[-30:]), 1e-6):.0f} fps  view={a.view if f_start is None else 'push FORWARD then f'}"
                             + (f"  REC {len(rec.rows)}" if rec is not None else ""))
                lines.append("space anchor  h home  f forward  t method  r rec  k template  q quit")
                for i, s in enumerate(reversed(lines)):
                    y = vis.shape[0] - 12 - 22 * i
                    cv2.putText(vis, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(vis, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow("mono teleop", vis)
                k = cv2.waitKey(1) & 0xFF
                if k in (27, ord("q")) or not sim.running:
                    break
                if k == ord(" "):
                    arm.reanchor()
                if k == ord("h"):
                    arm.go_home()
                if k == ord("k"):
                    template, tele, quick = None, None, QuickTemplate(side, a.wrist_middle_mm)
                if k == ord("t") and tele is not None:
                    tele.toggle_method()
                    print("PnP:", tele.pipe.pnp.method, tele.pipe.pnp.selection)
                if k == ord("f") and tele is not None and tele.T_ref is not None and status != "hold":
                    if f_start is None:
                        f_start = tele.T_ref[:3, 3].copy()
                    else:
                        d = tele.T_ref[:3, 3] - f_start
                        f_start = None
                        if np.linalg.norm(d) < 0.05:
                            print("손을 5cm 이상 움직인 뒤 f 를 누르세요")
                        else:
                            try:
                                R_bc = tele.R_bc = base_from_camera(down, d)
                                arm.reanchor()
                                print("앞 방향 설정됨")
                            except ValueError as e:
                                print(e)
                if k == ord("r"):
                    if rec is None:
                        rec = Recorder(sim)
                        print("기록 시작")
                    else:
                        if rec.rows:
                            rec.save(a.out, rcfg)
                        rec = None
    finally:
        if rec is not None and rec.rows:
            rec.save(a.out, rcfg)
        cv2.destroyAllWindows()
        sim.close()
    tot = sum(count.values())
    print(f"\n{n} frames, 처리 {1 / max(np.median(times), 1e-6):.0f} fps (카메라 대기 제외)" if times else "프레임 없음")
    if tot:
        print("상태: " + ", ".join(f"{k} {v} ({100 * v / tot:.0f}%)" for k, v in sorted(count.items()))
              + "   ok 조종 / anchor 기준 잡음 / hold 손 없음·무효 / jump 튐 버림")


if __name__ == "__main__":
    main()
