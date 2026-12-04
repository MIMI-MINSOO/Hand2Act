"""실제 AgileX PiPER 관절 명령 브리지 (piper_sdk 0.6.x, CAN).

손 → 목표 pose → IK 는 기존 시뮬레이션 teleop(`apps.teleop.ArmTeleop`)이 하고, 여기서는 그 IK
관절각을 실제 로봇에 안전하게 보내는 일만 한다.

명령이 튀지 않게 하는 장치 (모두 명령 스레드 안에서 보장):
  - track: 목표 관절각을 관절별 속도·가속도 제한 궤적으로 따라감 (follow_step)
  - travel(홈/휴식 이동): 관절 직선 경로 + min-jerk 시간 곡선 (시작·끝 속도·가속도 0).
    출발 전 경로 전체를 시뮬 FK 로 검사(path_check)하고, 움직이던 중이면 먼저 부드럽게 멈춘 뒤 출발
  - 스레드가 늦어도 밀린 틱을 몰아 보내지 않음 (늦으면 그만큼 느리게 움직일 뿐)
  - 보내기 직전 마지막 검사: 직전 명령과의 차이가 허용 속도×dt 를 넘으면 보내지 않고 FAULT
  - enable 전후로 컨트롤러 목표를 현재 자세로 계속 보냄 (켜는 순간 다른 자세로 가지 않게)
그 밖에: 관절 한계(+여유) 클램프, 프레임 간 목표 급변·지연 거부, arm_status·피드백 끊김·다른 프로그램
명령 감시. 종료 시 휴식 자세 도착을 확인한 뒤에만 토크를 끔.

SDK 호출은 ~/capstone_2026_mani/Cashier_policy-release/src/flare/robots/piper_robot.py 와 같다:
C_PiperInterface_V2(can) → ConnectPort → EnableArm(7) → MotionCtrl_2(0x01, 0x01, 속도%, 0x00)
→ JointCtrl(0.001°) / GripperCtrl(0.001 mm, 힘, 0x01, 0) → DisableArm(7).

단위: 관절 deg (SDK 정수는 0.001°), 그리퍼 개구 mm (SDK 정수는 0.001 mm), 시각 monotonic.
시뮬 모델(assets/piper, agx_arm_urdf)과 SDK 의 관절 0점·방향은 같다: Cashier piper_description.urdf 와
FK 회전 차 0°, 실제 로봇 컨트롤러 끝점(플랜지)과 시뮬 FK 차 3.6 mm (can_slave, 2026-11-30).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import sys
import threading
import time

import numpy as np

# SDK 문서의 관절 한계 (JointCtrl docstring, piper_param_manager 기본값과 같음)
SDK_JOINT_LIMITS_DEG = np.array([[-150., 150.], [0., 180.], [-170., 0.],
                                 [-100., 100.], [-70., 70.], [-120., 120.]])
ARM_STATUS_NAMES = {
    0x00: "normal", 0x01: "emergency_stop", 0x02: "no_solution", 0x03: "singularity",
    0x04: "target_exceeds_limit", 0x05: "joint_comm_error", 0x06: "brake_not_released",
    0x07: "collision", 0x08: "teach_overspeed", 0x09: "joint_status_error", 0x0A: "other_error",
    0x0B: "teach_record", 0x0C: "teach_exec", 0x0D: "teach_pause",
    0x0E: "controller_overtemp", 0x0F: "resistor_overtemp", 0xFF: "unknown"}
CTRL_MODE_NAMES = {0x00: "standby", 0x01: "can", 0x02: "teach", 0x03: "ethernet", 0x04: "wifi",
                   0x05: "remote", 0x06: "linkage_teach", 0x07: "offline_traj", 0xFF: "unknown"}

DEFAULTS = {
    "arm": "right", "can": "can_slave", "base_body": "right_base_link",
    "rate_hz": 200.0, "status_hz": 20.0,
    "controller_speed_pct": 50,     # 컨트롤러 MOVE J 속도 상한 (%). 궤적은 우리가 만들고 이건 이중 안전
    "max_joint_speed_dps": 20.0,    # track 관절 속도 상한
    "max_joint_acc_dps2": 150.0,
    "travel_speed_dps": 15.0,       # 홈/휴식 이동 최대 관절 속도 (min-jerk 최고 속도)
    "travel_acc_dps2": 60.0,
    "travel_min_z": 0.03,           # 이동 경로에서 팔 몸체·TCP 의 base 기준 최저 높이 [m]
    "max_target_step_deg": 8.0,     # 한 프레임(≈33 ms) 목표 관절 변화 상한. 넘으면 거부 + 일시정지
    "max_lag_deg": 20.0,            # 새 목표와 실측(또는 dry 명령) 차이 상한. 넘으면 거부 + 일시정지
    "max_follow_err_deg": 8.0,      # 보낸 명령과 실측 차이 상한 (live). 넘으면 로봇이 안 따라오는 것 → FAULT
    "mode_refresh_hz": 5.0,         # MotionCtrl_2(CAN, MOVE J) 재전송 주기 (Cashier lerobot 드라이버는 매 명령)
    "max_ik_err_m": 0.02,
    "joint_margin_deg": 3.0,        # track 목표는 SDK 관절 한계에서 이만큼 안쪽으로
    "gripper_open_mm": 70.0,        # g=1 일 때 명령 개구 [mm]. 로봇 그리퍼 최대 범위 설정(max_range_config 100)까지
    "gripper_closed_mm": 0.0,       # g=0 일 때 명령 개구 [mm]
    "gripper_effort": 1000,         # SDK 단위 0.001 N·m (Cashier 와 같은 값)
    "gripper_speed_mm_s": 100.0,
    "ready": "home",                # home: 시뮬 home_q 로 이동 | current: 시뮬을 현재 자세에 맞춤
    "rest_q_deg": [0.0, 0.5, 0.0, 4.0, 5.0, -8.0],   # Cashier DEFAULT_JOINTS_INIT 근처 휴식 자세
    "arrive_tol_deg": 2.0,
    "arrive_timeout_s": 10.0,       # min-jerk 궤적이 끝난 뒤 실측이 도착하기를 기다리는 시간
    "enable_timeout_s": 5.0,
    "feedback_timeout_s": 2.0,
    "feedback_stale_s": 0.5,        # live 중 피드백이 이만큼 안 바뀌면 FAULT (CAN 빠짐·전원 꺼짐)
    "disable_on_exit": True,
    "workspace_base": {"x": [0.10, 0.55], "y": [-0.35, 0.35], "z": [0.05, 0.45], "max_reach": 0.60},
    "pair_min_dist_m": 0.12,        # 양팔: 두 팔 링크(link3~집게)·TCP 사이 최소 거리 (시뮬 FK). 0 = 검사 안 함
    "pair_base_spacing_m": None,    # 실물 두 base 사이 거리 [m]. None = 시뮬 모델 간격(0.466 m)으로 계산
    "arms": {},                     # 팔별 덮어쓰기 {right: {can, base_body, workspace_base, ...}, left: {...}}
}
ARM_KEYS = {"can", "base_body", "workspace_base", "rest_q_deg", "gripper_open_mm", "gripper_closed_mm",
            "gripper_effort"}
GRIPPER_MAX_MM = 100.0              # SDK/펌웨어 그리퍼 최대 범위 설정값 (max_range_config: 0, 70, 100)


def gripper_mm(g01, c) -> float:
    """g ∈ [0,1] (0 닫힘, 1 열림) → 명령 개구 mm (팔별 closed~open)."""
    lo, hi = float(c["gripper_closed_mm"]), float(c["gripper_open_mm"])
    return lo + float(np.clip(g01, 0.0, 1.0)) * (hi - lo)


def gripper_g(mm, c) -> float:
    lo, hi = float(c["gripper_closed_mm"]), float(c["gripper_open_mm"])
    return float(np.clip((mm - lo) / max(hi - lo, 1e-6), 0.0, 1.0))


def robot_config(cfg, side: str | None = None) -> dict:
    """config 의 robot_real 항목 + 기본값. side 를 주면 robot_real.arms.<side> 덮어쓰기까지."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for k, v in dict(cfg.get("robot_real", {}) or {}).items():
        if k not in DEFAULTS:
            raise KeyError(f"robot_real.{k} 는 알 수 없는 설정")
        out[k] = dict(v) if isinstance(v, dict) else v
    arms = {k: dict(v) for k, v in dict(out.pop("arms") or {}).items()}
    for arm, over in arms.items():
        bad = set(over) - ARM_KEYS
        if bad:
            raise KeyError(f"robot_real.arms.{arm} 에 쓸 수 없는 키: {sorted(bad)} (가능: {sorted(ARM_KEYS)})")
    if side is not None:
        out["arm"] = side
        for k, v in arms.get(side, {}).items():
            out[k] = dict(v) if isinstance(v, dict) else v
    return out


def clamp_joints(q_deg, margin_deg: float = 0.0) -> np.ndarray:
    lo = SDK_JOINT_LIMITS_DEG[:, 0] + margin_deg
    hi = SDK_JOINT_LIMITS_DEG[:, 1] - margin_deg
    return np.clip(np.asarray(q_deg, float), lo, hi)


def follow_step(cmd, vel, target, vmax, amax, dt):
    """관절별 속도·가속도 제한 추종 한 스텝 → (cmd, vel).

    목표에서 멈출 수 있는 최대 속도를 넘지 않게 가속/감속한다. 이산 시간 정지 거리
    |오차| = v²/2a + v·dt/2 를 풀어 쓰므로 도착 직전 속도가 2·a·dt 이하로 줄어든 뒤 목표에 붙는다
    (기본값 기준 도착 틱의 속도 변화 ≤ 1.5 deg/s, 위치 ≤ 0.01 deg).
    목표가 갑자기 뒤로 가면 감속 거리만큼(v²/2a) 지나칠 수 있다.
    """
    cmd, vel, target = (np.asarray(x, float) for x in (cmd, vel, target))
    err = target - cmd
    h = 0.5 * amax * dt
    v_stop = -h + np.sqrt(h * h + 2.0 * amax * np.abs(err))
    v_des = np.sign(err) * np.minimum(v_stop, vmax)
    vel = vel + np.clip(v_des - vel, -amax * dt, amax * dt)
    step = vel * dt
    arrive = (np.abs(step) >= np.abs(err)) & (np.sign(step) == np.sign(err))
    cmd = np.where(arrive, target, cmd + step)
    vel = np.where(arrive, 0.0, vel)
    return cmd, vel


def minjerk(tau: float) -> float:
    """0→1 min-jerk: 시작·끝 속도·가속도 0. 최고 속도 = 1.875·거리/시간, 최고 가속 = 5.774·거리/시간²."""
    t = min(max(tau, 0.0), 1.0)
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def travel_duration(dist_deg: float, vmax: float, amax: float) -> float:
    return max(1.875 * dist_deg / vmax, np.sqrt(5.7735 * dist_deg / amax), 0.5)


@dataclass
class RobotState:
    t_ns: int
    q_deg: np.ndarray
    gripper_mm: float
    ctrl_mode: int = 0xFF
    arm_status: int = 0xFF
    motors_enabled: bool | None = None
    end_pose: np.ndarray = field(default_factory=lambda: np.full(6, np.nan))   # mm, deg
    stamp: float | None = None       # SDK 수신 시각. 바뀌지 않으면 피드백이 끊긴 것 (None = 확인 안 함)

    @property
    def status_name(self):
        return ARM_STATUS_NAMES.get(int(self.arm_status), f"0x{int(self.arm_status):02X}")


class SdkPiper:
    """piper_sdk 호출을 한곳에 모음. 테스트는 같은 메서드를 가진 가짜 드라이버로 바꾼다."""

    def __init__(self, can_name: str):
        self.can_name = can_name
        self.sdk = None

    def connect(self, send_init: bool):
        """send_init=False 면 아무 프레임도 보내지 않고 피드백만 읽는다 (dry/검사용)."""
        try:
            from piper_sdk import C_PiperInterface_V2
        except ImportError as e:
            raise ImportError("piper_sdk 없음: .venv/bin/pip install piper_sdk==0.6.1") from e
        self.sdk = C_PiperInterface_V2(self.can_name, judge_flag=True,
                                       start_sdk_joint_limit=True, start_sdk_gripper_limit=True)
        self.sdk.ConnectPort(piper_init=send_init)

    def set_gripper_range_mm(self, lo_mm: float, hi_mm: float):
        """SDK 쪽 그리퍼 명령 클램프 (기본 0~70 mm). 단위 m."""
        self.sdk.SetSDKGripperRangeParam(lo_mm / 1000.0, hi_mm / 1000.0)

    def version(self) -> str:
        from importlib.metadata import version
        return version("piper_sdk")

    def read(self) -> RobotState | None:
        s = self.sdk
        js, gr = s.GetArmJointMsgs(), s.GetArmGripperMsgs()
        st, ep = s.GetArmStatus(), s.GetArmEndPoseMsgs()
        # 관절과 상태 프레임이 모두 와야 유효 (상태가 안 왔으면 arm_status 기본값 0=정상으로 보이므로)
        if min(float(js.time_stamp or 0.0), float(st.time_stamp or 0.0)) <= 0:
            return None
        j = js.joint_state
        q = np.array([j.joint_1, j.joint_2, j.joint_3, j.joint_4, j.joint_5, j.joint_6], float) * 1e-3
        e = ep.end_pose
        end = np.array([e.X_axis, e.Y_axis, e.Z_axis, e.RX_axis, e.RY_axis, e.RZ_axis], float) * 1e-3
        return RobotState(time.monotonic_ns(), q, gr.gripper_state.grippers_angle * 1e-3,
                          int(st.arm_status.ctrl_mode), int(st.arm_status.arm_status),
                          self.motors_enabled(), end, float(js.time_stamp))

    def motors_enabled(self) -> bool | None:
        try:
            m = self.sdk.GetArmLowSpdInfoMsgs()
            return all(getattr(m, f"motor_{i}").foc_status.driver_enable_status for i in range(1, 7))
        except Exception:  # noqa: BLE001  (피드백 형식 차이 → 알 수 없음)
            return None

    def can_fps(self) -> float:
        return float(self.sdk.GetCanFps())

    def driver_report(self) -> dict | None:
        """모터 6개·그리퍼 드라이버의 enable/오류 (저속 피드백 0x261~, 그리퍼 0x2A8). 아직 안 왔으면 None."""
        lo = self.sdk.GetArmLowSpdInfoMsgs()
        if not float(lo.time_stamp or 0.0) > 0:
            return None
        motors = []
        for i in range(1, 7):
            f = getattr(lo, f"motor_{i}").foc_status
            motors.append({"enabled": bool(f.driver_enable_status), "error": bool(f.driver_error_status)})
        gs = self.sdk.GetArmGripperMsgs().gripper_state.foc_status       # status_code 는 원시 int
        gripper = {"enabled": bool(gs.driver_enable_status), "error": bool(gs.driver_error_status),
                   "voltage_too_low": bool(gs.voltage_too_low)}
        return {"motors": motors, "gripper": gripper}

    def foreign_command_hz(self) -> float:
        """버스에서 본 관절 명령(0x155~0x157) 빈도. 우리가 아직 아무것도 안 보냈는데 0 보다 크면
        다른 프로그램(또는 마스터 팔 연동)이 이 팔을 조종 중이다. socketcan 은 자기 송신을 받지 않음."""
        return float(self.sdk.GetArmJointCtrl().Hz)

    def enable(self, hold_q_deg, gripper_mm: float, effort: int, timeout_s: float) -> bool:
        """6축 enable 확인까지 (Cashier 와 같이 EnableArm 반복). CAN 제어 모드는 enable 뒤에 따로 설정.

        대기(standby) 상태에서 보낸 MotionCtrl_2 는 무시된다 (2026-11-30 실측: enable 후에도 standby 라
        JointCtrl 을 실행하지 않음). 목표 자세 프레임은 enable 전후로 현재 자세를 보내 둔다.
        """
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            self.send(hold_q_deg, gripper_mm, effort)
            self.sdk.EnableArm(7)
            time.sleep(0.2)
            if self.motors_enabled():
                return True
        return False

    def set_mode(self, speed_pct: int):
        self.sdk.MotionCtrl_2(0x01, 0x01, int(np.clip(speed_pct, 1, 100)), 0x00)

    def send(self, q_deg, gripper_mm: float, effort: int):
        q = [int(round(v * 1000)) for v in q_deg]
        self.sdk.JointCtrl(*q)
        self.sdk.GripperCtrl(int(round(gripper_mm * 1000)), int(effort), 0x01, 0)

    def estop(self):
        self.sdk.EmergencyStop(0x01)

    def disable(self):
        self.sdk.DisableArm(7)

    def close(self):
        if self.sdk is not None:
            try:
                self.sdk.DisconnectPort()
            except Exception:  # noqa: BLE001
                pass


class EchoPiper:
    """하드웨어 없는 드라이버: 보낸 관절을 그대로 실측으로 돌려줌 (--robot-can none, 재생 검사)."""

    can_name = "none"

    def __init__(self, q0_deg=None, gripper_mm=0.0):
        self.q = np.asarray(DEFAULTS["rest_q_deg"] if q0_deg is None else q0_deg, float).copy()
        self.g, self.sent, self.enabled = float(gripper_mm), 0, False

    def connect(self, send_init):
        pass

    def set_gripper_range_mm(self, lo_mm, hi_mm):
        pass

    def version(self):
        return "echo"

    def read(self):
        return RobotState(time.monotonic_ns(), self.q.copy(), self.g, 0x01, 0x00, self.enabled)

    def can_fps(self):
        return float("nan")

    def foreign_command_hz(self):
        return 0.0

    def enable(self, hold_q_deg, gripper_mm, effort, timeout_s):
        self.enabled = True
        return True

    def set_mode(self, speed_pct):
        pass

    def send(self, q_deg, gripper_mm, effort):
        self.q, self.g, self.sent = np.asarray(q_deg, float).copy(), float(gripper_mm), self.sent + 1

    def estop(self):
        self.enabled = False

    def disable(self):
        self.enabled = False

    def close(self):
        pass


class RobotAbort(RuntimeError):
    """사용자가 시작을 취소했거나 로봇이 시작 가능한 상태가 아님."""


def driver_text(rep: dict | None) -> str:
    """'J1 on · J2 on · … · J6 OFF+ERR · gripper off+ERR(저전압)' 형태 요약."""
    if not rep:
        return "드라이버 피드백 없음"
    parts = [f"J{i} " + ("on" if m["enabled"] else "OFF") + ("+ERR" if m["error"] else "")
             for i, m in enumerate(rep["motors"], 1)]
    g = rep["gripper"]
    parts.append("gripper " + ("on" if g["enabled"] else "off") + ("+ERR" if g["error"] else "")
                 + ("(저전압)" if g.get("voltage_too_low") else ""))
    return " · ".join(parts)


class PiperBridge:
    """시뮬 IK 관절각 → 실제 PiPER. live=False 면 enable·명령 전송을 절대 하지 않는다 (dry).

    path_check(q_from_deg, q_to_deg) -> (ok, 설명): 홈/휴식 이동 전에 관절 직선 경로를 검사.
    """

    def __init__(self, driver, rcfg: dict, *, live: bool, log=print, path_check=None, name: str = ""):
        self.d, self.c, self.live = driver, rcfg, bool(live)
        self.name = name
        tag = f"[robot {name}]" if name else "[robot]"
        self.log = (lambda m: log(m.replace("[robot]", tag))) if name else log
        self.path_check = path_check
        self.mode = "off"            # off | track | travel | fault | estop | stopped
        self.fault = ""
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.cmd = self.vel = self.target = self.last_accepted = None
        self.travel_target = None
        self._pending = None         # 멈춘 뒤 시작할 travel 목표
        self._travel = None          # (start, delta, T, tau)
        self.g_cmd = self.g_target = 0.0
        self.state: RobotState | None = None
        self.counts: dict[str, int] = {}
        self.sent_ticks = 0
        self.max_cmd_speed_dps = 0.0
        self.start_state: RobotState | None = None
        self.enabled = False
        self._last_sent = None

    # ------------------------------------------------------------ 시작
    def start(self, confirm=None):
        """연결 → 피드백 확인 → (live) 확인 후 enable. 컨트롤러 목표는 현재 자세로 유지."""
        self.prepare()
        if self.live and confirm is not None and not confirm():
            raise RobotAbort("사용자가 시작을 취소함")
        self.engage()

    def prepare(self):
        """연결·피드백·상태·드라이버·다른 프로그램 점검. 아무것도 켜거나 움직이지 않음."""
        self.d.connect(send_init=self.live)
        st = self._wait_feedback(float(self.c["feedback_timeout_s"]))
        self.start_state = self.state = st
        self._last_stamp, self._last_fresh = st.stamp, time.monotonic()
        self.log(f"[robot] {self.d.can_name}: q={np.round(st.q_deg, 1).tolist()} deg, "
                 f"gripper {st.gripper_mm:.1f} mm, status {st.status_name}, "
                 f"mode {CTRL_MODE_NAMES.get(st.ctrl_mode, st.ctrl_mode)}, motors enabled {st.motors_enabled}")
        if self.live and st.arm_status != 0x00:
            raise RobotAbort(f"로봇 상태가 정상이 아님 ({st.status_name}): 티칭 펜던트/전원 확인 후 다시 시작")
        time.sleep(0.6)                          # 명령 프레임 빈도·저속 피드백(40 Hz) 수집 창
        rep = self._driver_report()
        self.start_drivers = rep
        self._start_all_off = rep is not None and not any(m["enabled"] for m in rep["motors"])
        self.log(f"[robot] 드라이버: {driver_text(rep)}")
        if self.live:
            hz = float(getattr(self.d, "foreign_command_hz", lambda: 0.0)())
            if hz > 1.0:
                raise RobotAbort(f"{self.d.can_name} 에 다른 관절 명령이 {hz:.0f} Hz 로 흐르는 중 "
                                 "(Cashier teleop·마스터 팔 연동 등): 그 프로그램을 끄고 다시 시작")
            if rep is None and hasattr(self.d, "driver_report"):
                raise RobotAbort("모터 드라이버 상태를 확인할 수 없음 (저속 피드백 없음): check 로 확인 후 다시 시작")
            bad = [i for i, m in enumerate(rep["motors"], 1) if m["error"]] if rep else []
            if bad:
                raise RobotAbort(f"모터 드라이버 오류 J{bad} ({driver_text(rep)}): 팔을 받치고 팔 전원을 껐다 켠 뒤 "
                                 "`scripts/piper_teleop.sh check` 로 오류가 없는지 확인")
            if rep and rep["gripper"]["error"]:
                self.log("[robot] 경고: 그리퍼 드라이버 오류 → 관절 teleop 은 되지만 그리퍼는 안 움직일 수 있음")
        self.cmd, self.vel = st.q_deg.copy(), np.zeros(6)
        self.target = self.last_accepted = self.cmd.copy()
        lo, hi = sorted((float(self.c["gripper_closed_mm"]), float(self.c["gripper_open_mm"])))
        if not (0.0 <= lo and hi <= GRIPPER_MAX_MM):
            raise RobotAbort(f"그리퍼 범위 {lo}~{hi} mm 가 0~{GRIPPER_MAX_MM:.0f} mm 밖")
        if hasattr(self.d, "set_gripper_range_mm"):
            self.d.set_gripper_range_mm(0.0, max(hi, 70.0))
        self.g_cmd = self.g_target = float(np.clip(st.gripper_mm, lo, hi))
        self._last_sent = (self.cmd.copy(), self.g_cmd)

    def engage(self):
        """(live) enable → CAN 제어 모드 확인 → 명령 스레드 시작. dry 는 스레드만 (전송 없음)."""
        if self.live:
            q_now = self._wait_feedback(1.0).q_deg       # 확인을 기다리는 동안 누가 팔을 옮겼을 수도
            if np.abs(q_now - self.cmd).max() > 1.0:
                raise RobotAbort(f"확인 중 팔 자세가 바뀜 ({np.abs(q_now - self.cmd).max():.1f} deg): 다시 시작")
            ok = self.d.enable(self.cmd, self.g_cmd, self.c["gripper_effort"], float(self.c["enable_timeout_s"]))
            if not ok:
                self._abort_start(f"{self.c['enable_timeout_s']} s 안에 6축 enable 확인 실패 "
                                  f"({driver_text(self._driver_report())})")
            self.enabled = True
            # enable 된 뒤에 CAN 제어 모드 설정 → 피드백으로 CAN 모드 진입을 확인하기 전에는 움직이지 않음
            t0 = time.monotonic()
            st = None
            while time.monotonic() - t0 < 2.0:
                self.d.set_mode(self.c["controller_speed_pct"])
                self.d.send(self.cmd, self.g_cmd, self.c["gripper_effort"])      # 목표 = 현재 자세
                time.sleep(0.1)
                st = self.d.read()
                if st is not None and st.ctrl_mode == 0x01:
                    break
            if st is None or st.ctrl_mode != 0x01:
                mode = CTRL_MODE_NAMES.get(st.ctrl_mode, st.ctrl_mode) if st is not None else "?"
                self._abort_start(f"enable 후 컨트롤러가 CAN 제어 모드로 들어가지 않음 (mode {mode})")
            if np.abs(st.q_deg - self.cmd).max() > 1.0:
                self._abort_start(f"enable 중 팔 자세가 {np.abs(st.q_deg - self.cmd).max():.1f} deg 바뀜")
            self.state = st
            self.log("[robot] 모터 enable · CAN 제어 모드 확인 (목표 = 현재 자세)")
        self.mode = "track"
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="piper-bridge", daemon=True)
        self._thread.start()

    def release_unmoved(self):
        """다른 팔 시작 실패 등으로 중단: 아직 안 움직였으면 스레드를 멈추고, 시작 때 전부 꺼져 있었으면 다시 끔."""
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=1.0)
            self._thread = None
        st = self.state
        moved = st is None or np.abs(st.q_deg - self.start_state.q_deg).max() > 1.0
        if self.live and self.enabled and self._start_all_off and not moved:
            self.d.disable()
            self.enabled = False
            self.log("[robot] 시작 중단 → 켰던 모터를 다시 끔 (시작 전과 같은 상태)")
        self.d.close()

    def _abort_start(self, msg):
        """시작 실패: 시작 때 전부 꺼진 채 이 자세로 쉬고 있었으면 다시 끄고(원상태) 중단."""
        if self._start_all_off:
            self.d.disable()
            self.enabled = False
            msg += " → 켜졌던 모터를 다시 끔 (시작 전과 같은 상태)"
        else:
            msg += " → 시작 전에도 켜져 있던 모터가 있어 토크는 그대로 둠"
        raise RobotAbort(msg)

    def _driver_report(self):
        fn = getattr(self.d, "driver_report", None)
        if fn is None:
            return None
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            self.log(f"[robot] 드라이버 상태를 읽지 못함: {type(e).__name__}: {e}")
            return None

    def _wait_feedback(self, timeout_s):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            st = self.d.read()
            if st is not None and np.isfinite(st.q_deg).all():
                return st
            time.sleep(0.05)
        raise RobotAbort(f"{timeout_s:.0f} s 동안 {self.d.can_name} 에서 로봇 피드백 없음 (전원·CAN 확인)")

    # ------------------------------------------------------------ 명령
    @property
    def ready(self) -> bool:
        """teleop 목표를 받을 수 있는가 (이동 중·오류 아님)."""
        return self.mode == "track" and self._pending is None

    @property
    def faulted(self) -> bool:
        return self.mode in ("fault", "estop")

    def note(self, key):
        """결과 집계 (session summary 의 target_results)."""
        self.counts[key] = self.counts.get(key, 0) + 1
        return key

    _count = note

    def follow_reference(self) -> np.ndarray:
        """지연 판단 기준: live 는 실측, dry 는 내부 명령 (실제 로봇이 움직이지 않으므로)."""
        if self.live and self.state is not None:
            return self.state.q_deg
        return self.cmd

    def set_track_target(self, q_rad, g01) -> str:
        """teleop 목표 (시뮬 IK, rad) → 'ok' | 'clamped' | 'jump' | 'lag' | 'invalid' | 'busy' | 'fault'."""
        if self.faulted:
            return self.note("fault")
        if not self.ready:
            return self.note("busy")
        q = np.degrees(np.asarray(q_rad, float))
        if q.shape != (6,) or not np.isfinite(q).all():
            return self.note("invalid")
        g = float(g01) if g01 is not None and np.isfinite(g01) else None    # None: 그리퍼 목표 유지
        q_lim = clamp_joints(q, float(self.c["joint_margin_deg"]))
        with self.lock:
            if np.abs(q_lim - self.last_accepted).max() > float(self.c["max_target_step_deg"]):
                return self.note("jump")
            if np.abs(q_lim - self.follow_reference()).max() > float(self.c["max_lag_deg"]):
                return self.note("lag")
            self.target = q_lim
            self.last_accepted = q_lim.copy()
            if g is not None:
                self.g_target = gripper_mm(g, self.c)
        return self.note("clamped" if np.abs(q_lim - q).max() > 1e-6 else "ok")

    def move_to(self, q_deg, gripper_mm=None) -> bool:
        """관절 직선 + min-jerk 로 이동 예약. 움직이던 중이면 멈춘 뒤 출발. 경로 검사 실패면 False."""
        if self.faulted or self.mode not in ("track", "travel"):
            return False
        q = clamp_joints(q_deg)            # 홈·휴식 자세는 여유 없이 SDK 한계만
        # 실제 출발점: 진행 중인 이동이 있으면 그 목표, 아니면 현재 명령
        start = (self._pending if self._pending is not None else
                 self.travel_target if self.mode == "travel" else self.cmd).copy()
        if self.path_check is not None:
            ok, info = self.path_check(start, q)
            if not ok:
                self.log(f"[robot] 이동 거부: {info}")
                return False
        with self.lock:
            self._pending = q
            self.travel_target = q
            if gripper_mm is not None:
                self.g_target = float(np.clip(gripper_mm, *sorted((self.c["gripper_closed_mm"],
                                                                     self.c["gripper_open_mm"]))))
            self._arrive_deadline = None
        return True

    def travel_eta(self) -> float:
        """예약/진행 중 travel 의 남은 예상 시간 [s] (표시용)."""
        if self._travel is not None:
            _, _, T, tau = self._travel
            return max(0.0, (1.0 - tau) * T)
        if self._pending is not None:
            return travel_duration(float(np.abs(self._pending - self.cmd).max()),
                                   float(self.c["travel_speed_dps"]), float(self.c["travel_acc_dps2"]))
        return 0.0

    def poll_arrival(self) -> bool:
        """travel 이 끝나고 실측이 도착하면 track 으로 전환. → track 이면 True."""
        if self.mode == "track" and self._pending is None:
            return True
        if self.mode != "travel" or self._travel is None or self._travel[3] < 1.0:
            return False
        ref = self.state.q_deg if (self.live and self.state is not None) else self.cmd
        err = float(np.abs(ref - self.travel_target).max())
        if err <= float(self.c["arrive_tol_deg"]):
            with self.lock:
                self.cmd, self.vel = self.travel_target.copy(), np.zeros(6)
                self.target = self.last_accepted = self.travel_target.copy()
                self._travel = None
                self.mode = "track"
            return True
        if self._arrive_deadline is None:
            self._arrive_deadline = time.monotonic() + float(self.c["arrive_timeout_s"])
        elif time.monotonic() > self._arrive_deadline:
            self._set_fault(f"travel arrival timeout, max err {err:.1f} deg")
        return False

    def wait_arrival(self, interrupt_ok=True) -> bool:
        try:
            while True:
                if self.poll_arrival():
                    return True
                if self.faulted:
                    return False
                time.sleep(0.05)
        except KeyboardInterrupt:
            if not interrupt_ok:
                raise
            self.hold_here()
            self.log("[robot] 이동 중단 (Ctrl+C): 그 자리에서 부드럽게 멈춤")
        return False

    def hold_here(self):
        """진행 중 travel/track 을 취소하고 현재 명령 위치 근처에서 부드럽게 멈춤."""
        with self.lock:
            if self.mode == "travel" and self._travel is not None:
                start, delta, T, tau = self._travel
                # min-jerk 를 남은 구간 대신 현재 속도에서 감속하도록 track 으로 넘김
                ds = (minjerk(min(tau + 1e-3, 1.0)) - minjerk(tau)) / 1e-3 / T
                self.vel = delta * ds
                self._travel = None
                self.mode = "track"
            self._pending = None
            if self.mode == "track" and self.vel is not None:
                a = float(self.c["max_joint_acc_dps2"])
                self.target = self.cmd + np.sign(self.vel) * self.vel ** 2 / (2 * a)
                self.last_accepted = self.target.copy()

    def estop(self):
        """컨트롤러 비상정지(0x01). 이후 명령 없음. 해제·재시작은 로봇 쪽에서."""
        with self.lock:
            self.mode = "estop"
            self.fault = "emergency stop (key)"
        if self.live:
            self.d.estop()
        self.log("[robot] 비상정지 전송. 재개하려면 프로그램을 끝내고 로봇 상태를 확인한 뒤 다시 시작")

    def _set_fault(self, msg, hold_measured=True):
        """명령 중지. 피드백이 살아 있으면 컨트롤러 목표를 실측 자세로 덮어써서, 나중에 컨트롤러가
        반응하더라도 앞서 보낸 (실측과 먼) 목표로 움직이지 않게 한다."""
        with self.lock:
            if self.mode in ("fault", "estop"):
                return
            self.mode, self.fault = "fault", msg
        held = ""
        st = self.state
        if hold_measured and self.live and self.enabled and st is not None:
            try:
                self.d.send(st.q_deg, self.g_cmd, int(self.c["gripper_effort"]))
                held = ", 컨트롤러 목표 = 실측 자세"
            except Exception:  # noqa: BLE001
                pass
        self.log(f"[robot] FAULT: {msg} → 명령 중지{held}")

    # ------------------------------------------------------------ 스레드
    def _loop(self):
        dt = 1.0 / float(self.c["rate_hz"])
        every = max(1, int(round(float(self.c["rate_hz"]) / float(self.c["status_hz"]))))
        mode_every = max(1, int(round(float(self.c["rate_hz"]) / float(self.c["mode_refresh_hz"]))))
        vmax, amax = float(self.c["max_joint_speed_dps"]), float(self.c["max_joint_acc_dps2"])
        tv, ta = float(self.c["travel_speed_dps"]), float(self.c["travel_acc_dps2"])
        step_limit = max(vmax, tv) * dt * 1.05 + 1e-6          # 한 틱 관절 변화의 절대 상한
        gstep = float(self.c["gripper_speed_mm_s"]) * dt
        effort = int(self.c["gripper_effort"])
        next_t, k = time.monotonic(), 0
        while not self._stop.is_set():
            if k % every == 0:
                self._poll_status()
            q_send = None
            with self.lock:
                if self.mode == "track":
                    if self._pending is not None:
                        if np.abs(self.vel).max() > 1e-3:            # 먼저 부드럽게 멈춤
                            self.target = self.cmd + np.sign(self.vel) * self.vel ** 2 / (2 * amax)
                        else:
                            delta = self._pending - self.cmd
                            T = travel_duration(float(np.abs(delta).max()), tv, ta)
                            self._travel = (self.cmd.copy(), delta, T, 0.0)
                            self._pending = None
                            self.mode = "travel"
                    if self.mode == "track":
                        prev = self.cmd
                        self.cmd, self.vel = follow_step(self.cmd, self.vel, self.target, vmax, amax, dt)
                        self.max_cmd_speed_dps = max(self.max_cmd_speed_dps,
                                                     float(np.abs(self.cmd - prev).max() / dt))
                if self.mode == "travel" and self._travel is not None:
                    start, delta, T, tau = self._travel
                    tau = min(1.0, tau + dt / T)                      # 틱 단위 진행: 늦어도 건너뛰지 않음
                    self._travel = (start, delta, T, tau)
                    prev = self.cmd
                    self.cmd = start + delta * minjerk(tau)
                    self.vel = np.zeros(6)
                    self.max_cmd_speed_dps = max(self.max_cmd_speed_dps,
                                                 float(np.abs(self.cmd - prev).max() / dt))
                if self.mode in ("track", "travel"):
                    self.g_cmd += float(np.clip(self.g_target - self.g_cmd, -gstep, gstep))
                    q_send, g_send = self.cmd.copy(), self.g_cmd
            if q_send is not None:
                last_q, last_g = self._last_sent
                jump = float(np.abs(q_send - last_q).max())
                if jump > step_limit or abs(g_send - last_g) > gstep * 1.05 + 1e-6:
                    self._set_fault(f"command step {jump:.3f} deg/tick > {step_limit:.3f} (보내지 않음)")
                elif self.live:
                    try:
                        if k % mode_every == 0:                    # Cashier 와 같이 CAN·MOVE J 모드 유지
                            self.d.set_mode(self.c["controller_speed_pct"])
                        self.d.send(q_send, g_send, effort)
                        self.sent_ticks += 1
                    except Exception as e:  # noqa: BLE001
                        self._set_fault(f"send failed: {e}")
                if not self.faulted:
                    self._last_sent = (q_send, g_send)
            k += 1
            next_t += dt
            now = time.monotonic()
            if next_t <= now:                 # 늦었으면 밀린 틱을 몰아 보내지 않고 다음 틱부터
                next_t = now + dt
            time.sleep(next_t - now)

    def _poll_status(self):
        try:
            st = self.d.read()
        except Exception as e:  # noqa: BLE001
            self._set_fault(f"read failed: {e}")
            return
        now = time.monotonic()
        if st is not None and st.stamp is not None:
            if st.stamp != getattr(self, "_last_stamp", None):
                self._last_stamp, self._last_fresh = st.stamp, now
        elif st is not None:
            self._last_fresh = now
        if self.live and now - getattr(self, "_last_fresh", now) > float(self.c["feedback_stale_s"]):
            # 실측이 낡았으므로 실측 자세로 덮어쓰지 않음
            self._set_fault(f"no robot feedback for {now - self._last_fresh:.1f} s (CAN/전원)", hold_measured=False)
        if st is None:
            return
        self.state = st
        if not self.live:
            return
        if st.arm_status != 0x00:
            self._set_fault(f"arm_status {st.status_name}")
        elif self.enabled and st.ctrl_mode != 0x01:
            self._set_fault(f"컨트롤러가 CAN 제어 모드가 아님 ({CTRL_MODE_NAMES.get(st.ctrl_mode, st.ctrl_mode)})")
        elif self.mode in ("track", "travel") and self.cmd is not None:
            err = float(np.abs(self.cmd - st.q_deg).max())
            if err > float(self.c["max_follow_err_deg"]):
                self._set_fault(f"로봇이 명령을 따라오지 않음 (명령-실측 {err:.1f} deg > {self.c['max_follow_err_deg']})")

    # ------------------------------------------------------------ 기록·표시
    def snapshot(self) -> dict:
        with self.lock:
            st = self.state
            nan6 = np.full(6, np.nan)
            ref = self.follow_reference()
            target = self.travel_target if self.mode == "travel" or self._pending is not None else self.target
            return {
                "robot_mode": self.mode,
                "robot_q_target_deg": (target if target is not None else nan6).copy(),
                "robot_q_cmd_deg": (self.cmd if self.cmd is not None else nan6).copy(),
                "robot_q_meas_deg": st.q_deg.copy() if st is not None else nan6,
                "robot_gripper_target_mm": float(self.g_target),
                "robot_gripper_cmd_mm": float(self.g_cmd),
                "robot_gripper_meas_mm": float(st.gripper_mm) if st is not None else np.nan,
                "robot_arm_status": int(st.arm_status) if st is not None else -1,
                "robot_state_ns": int(st.t_ns) if st is not None else -1,
                "robot_lag_deg": (float(np.abs(target - ref).max())
                                  if target is not None and ref is not None else np.nan),
            }

    def status_text(self) -> str:
        tag = "LIVE" if self.live else "DRY"
        if self.faulted:
            return f"ROBOT {tag} {self.mode.upper()}: {self.fault}"
        if self.mode == "travel" or self._pending is not None:
            return f"ROBOT {tag} moving ({self.travel_eta():.0f}s)"
        return f"ROBOT {tag} {self.mode} lag {self.snapshot()['robot_lag_deg']:.1f}deg"

    def short_status(self) -> str:
        """화면용 짧은 ASCII 상태 (MuJoCo 라벨·OpenCV 글자는 한글 불가, 길이 제한). 자세한 오류는 터미널 로그."""
        tag = "LIVE" if self.live else "DRY"
        if self.mode == "estop":
            return f"{tag} ESTOP"
        if self.faulted:
            return f"{tag} FAULT"
        if self.mode == "travel" or self._pending is not None:
            return f"{tag} moving {self.travel_eta():.0f}s"
        lag = self.snapshot()["robot_lag_deg"]
        return f"{tag} {self.mode} {lag:.1f}d" if np.isfinite(lag) else f"{tag} {self.mode}"

    def summary(self) -> dict:
        return {"mode_at_exit": self.mode, "fault": self.fault, "target_results": dict(self.counts),
                "sent_ticks": self.sent_ticks, "max_cmd_speed_dps": self.max_cmd_speed_dps}

    # ------------------------------------------------------------ 종료
    def shutdown(self, rest_q_deg=None, disable=True, auto_rest=True, ask=None):
        """종료 (한 팔). 양팔은 shutdown_bridges 로 함께. 규칙은 shutdown_bridges 참고."""
        shutdown_bridges([self], {self: rest_q_deg}, {self: disable}, auto_rest=auto_rest, ask=ask)

    def _ask_terminal(self, question: str) -> bool:
        return ask_terminal(f"{self.mode}{': ' + self.fault if self.fault else ''}", question, self.log)


def ask_terminal(context: str, question: str, log=print) -> bool:
    """Enter → True, Ctrl+C/EOF/터미널 아님 → False. 메인 스레드에서만 부를 것 (Ctrl+C 를 받기 위해)."""
    if not sys.stdin.isatty():
        log(f"[robot] 터미널이 아니라 확인 불가 → 아니오: {question}")
        return False
    bar = "!" * 72
    print(f"\n{bar}\n  [robot] {context}\n  {question}\n{bar}", flush=True)
    try:
        sys.stdin.readline()
        return True
    except (KeyboardInterrupt, EOFError):
        return False


def wait_bridges(bridges) -> dict:
    """여러 팔의 travel 도착을 함께 기다림 → {bridge: 도착 여부}. Ctrl+C 면 모두 그 자리에서 멈춤."""
    done = {b: False for b in bridges}
    try:
        while True:
            for b in bridges:
                if not done[b] and not b.faulted:
                    done[b] = b.poll_arrival()
            if all(done[b] or b.faulted for b in bridges):
                return done
            time.sleep(0.05)
    except KeyboardInterrupt:
        for b in bridges:
            b.hold_here()
        print("[robot] 이동 중단 (Ctrl+C): 그 자리에서 부드럽게 멈춤", flush=True)
        return done


def shutdown_bridges(bridges, rest_q_deg: dict, disable: dict, *, auto_rest=True, ask=None):
    """종료 (한 팔·양팔 공통, 메인 스레드).

    auto_rest=True (q 로 정상 종료): 모든 팔을 함께 휴식 자세로 이동 → 도착한 팔은 토크 끔.
    auto_rest=False (Ctrl+C·오류): 먼저 모두 그 자리에서 멈추고, 휴식 자세 이동은 한 번 확인을 받은 뒤에만.
    도착하지 못한 팔의 토크는 팔마다 확인을 받은 뒤에만 끔. ask(질문) -> bool (기본: 터미널 Enter).
    """
    active = [b for b in bridges if b._thread is not None]
    for b in bridges:
        if b._thread is None:
            b.d.close()
    if not active:
        return
    ask = ask or (lambda q: ask_terminal("종료", q, active[0].log))
    movable = [b for b in active if b.live and b.enabled and not b.faulted]
    arrived = {b: False for b in active}
    if movable and not auto_rest:
        for b in movable:
            b.hold_here()
    with_rest = [b for b in movable if rest_q_deg.get(b) is not None]
    if with_rest and (auto_rest or ask("Enter → 휴식 자세로 천천히 이동 후 토크 끔 / Ctrl+C → 지금 자리에서 멈춘 채 종료")):
        moving = [b for b in with_rest if b.move_to(rest_q_deg[b])]
        if moving:
            eta = max(b.travel_eta() for b in moving)
            moving[0].log(f"[robot] 휴식 자세로 이동 중 (약 {eta:.0f} s, Ctrl+C: 그 자리 정지)")
            arrived.update(wait_bridges(moving))
            for b in moving:
                b.log(f"[robot] 휴식 자세 {'도착' if arrived[b] else '미도착'}")
    for b in active:
        b._stop.set()
        b._thread.join(timeout=1.0)
        b._thread = None
    for b in active:
        if b.live and b.enabled and disable.get(b, True):
            name = f" [{b.name}]" if b.name else ""
            if arrived[b] or ask(f"팔{name}을 손으로 받친 뒤 Enter → 토크 끔 (팔이 떨어질 수 있음) / "
                                 "Ctrl+C → 토크를 켠 채 종료 (팔은 지금 자세 유지)"):
                b.d.disable()
                b.enabled = False
                b.log("[robot] 토크 끔")
            else:
                b.log("[robot] 토크를 켠 채 종료 (팔은 마지막 명령 자세를 유지)")
        b.mode = "stopped" if not b.faulted else b.mode
        b.d.close()


class ArmPairGuard:
    """양팔: 두 팔의 링크 원점(link3~집게)·TCP 사이 최소 거리를 시뮬 FK 로 계산."""

    def __init__(self, model, arms: dict, min_dist: float, base_spacing: float | None = None):
        """arms: {side: (joint_names, base_body, tcp_site)}.

        base_spacing: 실물 두 base 사이 거리. 주면 두 번째 팔의 점들을 base 를 잇는 방향으로
        (실물 - 시뮬 간격)만큼 옮겨서 실물 배치 기준 거리로 계산한다.
        """
        import mujoco
        self.mj, self.model, self.data = mujoco, model, mujoco.MjData(model)
        self.min_dist = float(min_dist)
        self.adr, self.points = {}, {}
        for side, (joints, base, site) in arms.items():
            pc = PathChecker(model, joints, base, site, 0.0)
            self.adr[side] = pc.adr
            self.points[side] = (pc.bodies, pc.site)
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        b0, b1 = (data.xpos[model.body(base).id].copy() for _, base, _ in arms.values())
        self.sim_spacing = float(np.linalg.norm(b1 - b0))
        self.shift = np.zeros(3)
        if base_spacing is not None:
            self.shift = (float(base_spacing) - self.sim_spacing) * (b1 - b0) / self.sim_spacing

    def distance(self, q_deg: dict) -> float:
        d = self.data
        for side, q in q_deg.items():
            d.qpos[self.adr[side]] = np.radians(q)
        self.mj.mj_kinematics(self.model, d)
        pts = {}
        for side, (bodies, site) in self.points.items():
            pts[side] = np.vstack([d.xpos[bodies], d.site_xpos[site][None]])
        a, b = list(pts.values())
        b = b + self.shift
        return float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)))

    def ok(self, q_deg: dict) -> tuple[bool, float]:
        dist = self.distance(q_deg)
        return dist >= self.min_dist, dist


class TcpWorkspace:
    """시뮬 FK 로 명령 관절의 TCP 를 로봇 base 좌표에서 계산해 작업공간 상자 안인지 확인."""

    def __init__(self, model, base_body: str, box: dict):
        import mujoco
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        b = model.body(base_body).id
        self.R, self.p = data.xmat[b].reshape(3, 3).copy(), data.xpos[b].copy()
        self.lo = np.array([box["x"][0], box["y"][0], box["z"][0]], float)
        self.hi = np.array([box["x"][1], box["y"][1], box["z"][1]], float)
        self.max_reach = float(box.get("max_reach", np.inf))

    def to_base(self, p_world):
        return self.R.T @ (np.asarray(p_world, float) - self.p)

    def check(self, kin, q_rad):
        p = self.to_base(kin.fk(q_rad)[0])
        ok = bool(np.all(p >= self.lo) and np.all(p <= self.hi) and np.linalg.norm(p) <= self.max_reach)
        return ok, p


class PathChecker:
    """관절 직선 경로(travel 이 실제로 따라가는 경로)를 시뮬 FK 로 검사.

    팔 링크 원점(link3 부터 그리퍼까지)과 TCP 가 base 기준 min_z 아래로 내려가면 거부한다.
    링크 원점만 보므로 메시 두께는 min_z 여유로 덮는다.
    """

    def __init__(self, model, joint_names, base_body: str, tcp_site: str, min_z: float, samples: int = 80):
        import mujoco
        self.mj, self.model = mujoco, model
        self.data = mujoco.MjData(model)
        self.adr = [model.joint(n).qposadr[0] for n in joint_names]
        self.base = model.body(base_body).id
        self.site = model.site(tcp_site).id
        root = self.base
        kids = [b for b in range(model.nbody) if self._under(b, root)]
        depth = {b: self._depth(b, root) for b in kids}
        self.bodies = [b for b in kids if depth[b] >= 3]       # base(0)·link1(1)·link2(2) 제외
        self.min_z, self.samples = float(min_z), int(samples)

    def _under(self, b, root):
        while b > 0:
            if b == root:
                return True
            b = self.model.body_parentid[b]
        return False

    def _depth(self, b, root):
        d = 0
        while b != root:
            b, d = self.model.body_parentid[b], d + 1
        return d

    def lowest(self, q_deg):
        d = self.data
        d.qpos[self.adr] = np.radians(q_deg)
        self.mj.mj_kinematics(self.model, d)
        R, p = d.xmat[self.base].reshape(3, 3), d.xpos[self.base]
        z = {self.model.body(b).name: float((R.T @ (d.xpos[b] - p))[2]) for b in self.bodies}
        z["tcp"] = float((R.T @ (d.site_xpos[self.site] - p))[2])
        name = min(z, key=z.get)
        return z[name], name

    def __call__(self, q_from_deg, q_to_deg):
        q0, q1 = np.asarray(q_from_deg, float), np.asarray(q_to_deg, float)
        worst = (np.inf, "")
        for s in np.linspace(0.0, 1.0, self.samples):
            worst = min(worst, self.lowest(q0 + s * (q1 - q0)))
        ok = worst[0] >= self.min_z
        return ok, (f"경로 최저 높이 {worst[0]:.3f} m ({worst[1]}), 하한 {self.min_z:.3f} m")


def confirm_terminal(message: str):
    """live 시작 전 터미널 확인. 'yes' 를 입력해야 진행."""
    def ask():
        if not sys.stdin.isatty():
            print("[robot] 터미널이 아니라 확인을 받을 수 없음 → 취소", flush=True)
            return False
        print(message, flush=True)
        try:
            return sys.stdin.readline().strip().lower() == "yes"
        except (KeyboardInterrupt, EOFError):
            return False
    return ask
