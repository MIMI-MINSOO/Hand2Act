"""실제 PiPER 브리지 (하드웨어 없이): 튐 방지, 거부 규칙, dry 무전송, 시작·종료 순서, 앱 연결."""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

import handdata.robot.piper_real as pr
from handdata.config import load_config
from handdata.robot.kinematics import MjKinematics
from handdata.robot.piper_real import (DEFAULTS, EchoPiper, PathChecker, PiperBridge, RobotAbort,
                                       RobotState, SdkPiper, TcpWorkspace, clamp_joints, follow_step,
                                       minjerk, robot_config)

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs/mono_d415_piper_real.yaml")
SESSION = ROOT / "shared/depth_eval/mono_20261130_190255_mggba0pp"
REST = DEFAULTS["rest_q_deg"]


class FakeArm:
    """SDK 드라이버 흉내: 호출과 보낸 관절을 기록하고, follow=True 면 보낸 관절로 즉시 이동."""

    can_name = "fake"

    def __init__(self, q0=(0, 30, -30, 0, 20, 0), follow=True, status=0x00):
        self.q, self.g = np.asarray(q0, float), 10.0
        self.follow, self.status = follow, status
        self.stamp = None                       # float 로 고정하면 피드백이 멈춘 것처럼 보임
        self.ctrl_mode = 0x01                   # MotionCtrl_2 후 컨트롤러 모드 (0x00 standby 로 두면 CAN 진입 실패)
        self.calls, self.sent = [], []

    def _log(self, *c):
        self.calls.append(c)

    def connect(self, send_init):
        self._log("connect", send_init)

    def version(self):
        return "fake"

    def read(self):
        return RobotState(time.monotonic_ns(), self.q.copy(), self.g, self.ctrl_mode, self.status, True,
                          stamp=self.stamp)

    enable_ok = True

    def enable(self, hold_q_deg, gripper_mm, effort, timeout_s):
        self._log("enable", np.asarray(hold_q_deg, float).copy())
        return self.enable_ok

    def set_mode(self, speed_pct):
        self._log("mode", speed_pct)

    def send(self, q_deg, gripper_mm, effort):
        self._log("send")
        self.sent.append(np.asarray(q_deg, float).copy())
        if self.follow:
            self.q, self.g = np.asarray(q_deg, float).copy(), float(gripper_mm)

    def estop(self):
        self._log("estop")

    def disable(self):
        self._log("disable")

    def close(self):
        self._log("close")

    def names(self):
        return [c[0] for c in self.calls]


def rcfg(**kw):
    c = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    c.update(rate_hz=500.0, status_hz=100.0, travel_speed_dps=600.0, travel_acc_dps2=20000.0,
             arrive_timeout_s=3.0)
    c.update(kw)
    return c


def bridge(arm, live=True, **kw):
    return PiperBridge(arm, rcfg(**kw.pop("cfg", {})), live=live, log=lambda *_: None, **kw)


def wait_for(pred, timeout=3.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.005)
    return False


def max_tick_step(sent):
    return float(np.abs(np.diff(np.stack(sent), axis=0)).max()) if len(sent) > 1 else 0.0


# ---------------------------------------------------------------- 궤적
def test_follow_step_respects_speed_and_acceleration_and_arrives():
    vmax, amax, dt = 20.0, 150.0, 0.005
    cmd, vel = np.zeros(6), np.zeros(6)
    target = np.array([30., -10., 5., 0., 60., -45.])
    speeds = []
    for _ in range(4000):
        prev_v = vel.copy()
        new, vel = follow_step(cmd, vel, target, vmax, amax, dt)
        speeds.append(np.abs(new - cmd).max() / dt)
        snap = (new == target) & (cmd != target)            # 도착 틱: 남은 a·dt 수준 속도를 0으로
        dv = np.abs(vel - prev_v)
        assert np.all(dv[~snap] <= amax * dt + 1e-9) and np.all(dv[snap] <= 2 * amax * dt + 1e-9)
        assert np.all(np.abs(new - target) <= np.abs(cmd - target) + 1e-9)    # 정지 목표는 지나치지 않음
        cmd = new
    assert np.allclose(cmd, target) and max(speeds) <= vmax + 1e-6


def test_minjerk_profile_starts_and_ends_at_rest():
    assert minjerk(0) == 0 and minjerk(1) == 1
    d = np.diff([minjerk(t) for t in np.linspace(0, 1, 1001)]) * 1000
    assert d[0] < 1e-4 and d[-1] < 1e-4 and abs(d.max() - 1.875) < 1e-2


def test_clamp_joints_margin():
    assert np.allclose(clamp_joints([200, -5, 10, 0, 80, -130], 3.0), [147, 3, -3, 0, 67, -117])


def test_robot_config_rejects_unknown_key():
    assert robot_config(CFG)["can"] == "can_slave"
    with pytest.raises(KeyError):
        robot_config({"robot_real": {"max_speed": 1}})


# ---------------------------------------------------------------- 시작
def test_dry_never_enables_or_sends():
    arm = FakeArm()
    b = bridge(arm, live=False)
    b.start(confirm=lambda: pytest.fail("dry 는 확인을 묻지 않음"))
    assert b.set_track_target(np.radians([5, 35, -35, 0, 25, 0]), 0.5) == "ok"
    assert wait_for(lambda: np.abs(b.cmd - [5, 35, -35, 0, 25, 0]).max() < 1e-6)
    assert b.move_to([0, 10, -10, 0, 0, 0]) and b.wait_arrival()
    b.shutdown(rest_q_deg=REST, disable=True)
    assert arm.names() == ["connect", "close"] and arm.calls[0] == ("connect", False)


def test_live_start_requires_confirmation():
    arm = FakeArm()
    with pytest.raises(RobotAbort):
        bridge(arm).start(confirm=lambda: False)
    assert "enable" not in arm.names() and "send" not in arm.names()


def test_live_refuses_abnormal_status():
    with pytest.raises(RobotAbort, match="collision"):
        bridge(FakeArm(status=0x07)).start(confirm=lambda: True)


def test_live_refuses_when_another_program_commands_the_bus():
    arm = FakeArm()
    arm.foreign_command_hz = lambda: 30.0
    with pytest.raises(RobotAbort, match="다른 관절 명령"):
        bridge(arm).start(confirm=lambda: True)
    assert "enable" not in arm.names()


def drivers(on=(False,) * 6, err=(False,) * 6, g_err=False):
    return {"motors": [{"enabled": a, "error": b} for a, b in zip(on, err)],
            "gripper": {"enabled": False, "error": g_err, "voltage_too_low": g_err}}


def test_live_refuses_motor_driver_error_before_enable():
    arm = FakeArm()
    arm.driver_report = lambda: drivers(err=(False,) * 5 + (True,))      # 2026-11-30 실제: J6 오류
    with pytest.raises(RobotAbort, match=r"J\[6\]"):
        bridge(arm).start(confirm=lambda: pytest.fail("오류면 확인도 묻지 않음"))
    assert "enable" not in arm.names() and "send" not in arm.names()


def test_enable_failure_restores_all_off_start():
    arm = FakeArm()
    arm.driver_report = lambda: drivers()                              # 시작: 전부 꺼짐
    arm.enable_ok = False
    with pytest.raises(RobotAbort, match="다시 끔"):
        bridge(arm).start(confirm=lambda: True)
    assert arm.names()[-1] == "disable"


def test_enable_failure_keeps_torque_if_some_motors_were_already_on():
    arm = FakeArm()
    arm.driver_report = lambda: drivers(on=(True,) * 5 + (False,))
    arm.enable_ok = False
    with pytest.raises(RobotAbort, match="그대로 둠"):
        bridge(arm).start(confirm=lambda: True)
    assert "disable" not in arm.names()


def test_gripper_driver_error_only_warns():
    arm = FakeArm()
    arm.driver_report = lambda: drivers(g_err=True)
    logs = []
    b = PiperBridge(arm, rcfg(), live=True, log=logs.append)
    b.start(confirm=lambda: True)
    assert b.enabled and any("그리퍼 드라이버 오류" in m for m in logs)
    b.shutdown(rest_q_deg=None, disable=False)


def test_can_mode_not_entered_aborts_and_restores_off():
    """2026-11-30 실측: enable 후 standby 에 머물러 JointCtrl 무시 → 움직이기 전에 중단하고 다시 끔."""
    arm = FakeArm()
    arm.driver_report = lambda: drivers()
    arm.ctrl_mode = 0x00
    with pytest.raises(RobotAbort, match="CAN 제어 모드"):
        bridge(arm).start(confirm=lambda: True)
    assert arm.names()[-1] == "disable"
    assert all(np.allclose(q, [0, 30, -30, 0, 20, 0]) for q in arm.sent)   # 현재 자세 말고는 안 보냄


def test_robot_not_following_faults_early_and_holds_measured():
    """컨트롤러가 명령을 실행하지 않으면 travel 끝(12 s+)까지 기다리지 않고 명령-실측 차이로 바로 FAULT."""
    arm = FakeArm()
    b = bridge(arm, cfg=dict(travel_speed_dps=60.0, travel_acc_dps2=200.0))
    b.start(confirm=lambda: True)
    arm.follow = False
    t0 = time.monotonic()
    assert b.move_to([0, 120, -100, 0, 20, 0])
    assert wait_for(lambda: b.faulted, 5.0) and "따라오지 않음" in b.fault
    assert time.monotonic() - t0 < 3.0
    assert np.allclose(arm.sent[-1], [0, 30, -30, 0, 20, 0])        # 마지막 목표 = 실측 자세
    b.shutdown(rest_q_deg=None, disable=True, ask=lambda q: False)


def test_leaving_can_mode_while_running_faults():
    arm = FakeArm()
    b = bridge(arm)
    b.start(confirm=lambda: True)
    arm.ctrl_mode = 0x00
    assert wait_for(lambda: b.faulted) and "CAN 제어 모드" in b.fault
    b.shutdown(rest_q_deg=None, disable=True, ask=lambda q: False)


def test_live_refuses_if_arm_moved_during_confirmation():
    arm = FakeArm()

    def confirm():
        arm.q = arm.q + [5, 0, 0, 0, 0, 0]                  # 확인 기다리는 동안 누가 팔을 밂
        return True
    with pytest.raises(RobotAbort, match="자세가 바뀜"):
        bridge(arm).start(confirm=confirm)
    assert "enable" not in arm.names()


def test_enable_holds_current_pose_and_first_command_is_current_pose():
    arm = FakeArm(q0=(-4, 0, 0, 3, 18.5, -6.6))
    b = bridge(arm)
    b.start(confirm=lambda: True)
    enable = [c for c in arm.calls if c[0] == "enable"][0]
    assert np.allclose(enable[1], [-4, 0, 0, 3, 18.5, -6.6])
    assert wait_for(lambda: len(arm.sent) > 3)
    assert np.allclose(arm.sent[0], [-4, 0, 0, 3, 18.5, -6.6])
    b.shutdown(rest_q_deg=None, disable=False)


def test_sdk_enable_sends_hold_target_before_enable():
    """SdkPiper.enable: MotionCtrl_2·JointCtrl(현재 자세)를 EnableArm 보다 먼저 보냄."""
    log = []

    class Sdk:
        enabled = False

        def MotionCtrl_2(self, *a):
            log.append(("mode", a))

        def JointCtrl(self, *q):
            log.append(("joint", q))

        def GripperCtrl(self, *a):
            log.append(("grip", a))

        def EnableArm(self, n):
            log.append(("enable", n))
            Sdk.enabled = True

        def GetArmLowSpdInfoMsgs(self):
            m = SimpleNamespace(foc_status=SimpleNamespace(driver_enable_status=Sdk.enabled))
            return SimpleNamespace(**{f"motor_{i}": m for i in range(1, 7)})

    d = SdkPiper("x")
    d.sdk = Sdk()
    assert d.enable([-4.084, 0, 0, 3.049, 18.545, -6.569], 7.1, 1000, 1.0)
    kinds = [k for k, _ in log]
    assert kinds.index("joint") < kinds.index("enable") and "mode" not in kinds   # 모드는 enable 뒤 따로
    assert log[kinds.index("joint")][1] == (-4084, 0, 0, 3049, 18545, -6569)
    assert ("grip", (7100, 1000, 0x01, 0)) in log


# ---------------------------------------------------------------- 튐 방지
def test_travel_is_smooth_min_jerk():
    arm = FakeArm()
    b = bridge(arm, cfg=dict(travel_speed_dps=90.0, travel_acc_dps2=600.0))
    b.start(confirm=lambda: True)
    n0 = len(arm.sent)
    assert b.move_to([20, 60, -60, 10, 40, 10]) and b.wait_arrival()
    seg = arm.sent[n0:]
    dt = 1 / 500.0
    steps = np.abs(np.diff(np.stack(seg), axis=0)).max(1)
    assert steps.max() <= 90.0 * dt * 1.05                  # 최고 속도 ≤ travel_speed
    moving = np.nonzero(steps > 1e-9)[0]
    assert steps[moving[0]] < 0.01 and steps[moving[-1]] < 0.01      # 출발·도착 속도 ≈ 0
    assert np.allclose(arm.q, [20, 60, -60, 10, 40, 10]) and b.ready
    b.shutdown(rest_q_deg=None, disable=False)


def test_move_while_tracking_stops_first_then_travels():
    arm = FakeArm()
    b = bridge(arm)
    b.start(confirm=lambda: True)
    q = np.radians(arm.q)
    for k in range(20):                                    # 계속 움직이는 목표
        b.set_track_target(q + np.radians([0.4 * k, 0, 0, 0, 0, 0]), 1.0)
        time.sleep(0.01)
    n0 = len(arm.sent)
    assert b.move_to(REST) and b.wait_arrival()
    assert max_tick_step(arm.sent[n0 - 1:]) <= max(20.0, 600.0) / 500 * 1.05
    b.shutdown(rest_q_deg=None, disable=False)


def test_hold_here_mid_travel_decelerates_without_jump():
    arm = FakeArm()
    b = bridge(arm, cfg=dict(travel_speed_dps=60.0, travel_acc_dps2=200.0))
    b.start(confirm=lambda: True)
    assert b.move_to([60, 60, -60, 0, 20, 0])
    assert wait_for(lambda: b.mode == "travel" and b._travel[3] > 0.4)
    b.hold_here()
    time.sleep(0.6)
    assert b.mode == "track" and arm.q[0] < 59                # 목표까지 가지 않고 멈춤
    assert max_tick_step(arm.sent) <= 60.0 / 500 * 1.05
    q_stop = arm.q.copy()
    time.sleep(0.1)
    assert np.allclose(arm.q, q_stop)
    b.shutdown(rest_q_deg=None, disable=False)


def test_command_step_guard_blocks_any_jump(monkeypatch):
    """궤적 계산이 어떤 이유로든 튀면 보내지 않고 FAULT."""
    arm = FakeArm()
    b = bridge(arm)
    b.start(confirm=lambda: True)
    assert wait_for(lambda: len(arm.sent) > 2)
    q_before = arm.q.copy()
    monkeypatch.setattr(pr, "follow_step", lambda cmd, vel, *a: (cmd + 10.0, vel))
    assert wait_for(lambda: b.faulted) and "command step" in b.fault
    assert np.allclose(arm.q, q_before)                       # 튄 명령은 한 번도 안 나감
    b.shutdown(rest_q_deg=None, disable=True, ask=lambda q: False)


def test_path_check_refuses_travel():
    arm = FakeArm()
    b = bridge(arm, path_check=lambda q0, q1: (False, "경로 최저 높이 -0.1 m"))
    b.start(confirm=lambda: True)
    assert not b.move_to(REST) and b.mode == "track" and b.ready
    b.shutdown(rest_q_deg=None, disable=False)


# ---------------------------------------------------------------- 추종 규칙
def test_live_track_jump_lag_and_quit_sequence():
    arm = FakeArm()
    b = bridge(arm)
    b.start(confirm=lambda: True)
    q0 = np.radians(arm.q)
    assert b.set_track_target(q0 + np.radians([2, 1, -1, 0, 1, 0]), 1.0) == "ok"
    assert wait_for(lambda: np.allclose(arm.q, np.degrees(q0) + [2, 1, -1, 0, 1, 0], atol=1e-6))
    assert wait_for(lambda: abs(arm.g - 70.0) < 1e-6)               # g=1 → 70 mm (속도 제한 후 도착)
    assert b.set_track_target(q0 + np.radians([12, 0, 0, 0, 0, 0]), 1.0) == "jump"   # > 8 deg/frame
    arm.follow = False                                              # 로봇이 안 따라옴 → 지연 감지
    results = []
    for _ in range(5):
        results.append(b.set_track_target(np.radians(b.last_accepted + [6.0, 0, 0, 0, 0, 0]), 1.0))
        time.sleep(0.02)
    assert results[:3] == ["ok"] * 3 and "lag" in results
    arm.follow = True
    b.shutdown(rest_q_deg=REST, disable=True)                      # q 정상 종료: 휴식 이동 → 토크 끔
    assert arm.names()[-2:] == ["disable", "close"]
    assert np.allclose(arm.q, clamp_joints(REST), atol=1e-6)
    assert max_tick_step(arm.sent) <= 600.0 / 500 * 1.05


def test_ctrl_c_exit_holds_in_place_unless_confirmed():
    arm = FakeArm()
    b = bridge(arm)
    b.start(confirm=lambda: True)
    asked = []
    b.shutdown(rest_q_deg=REST, disable=True, auto_rest=False, ask=lambda q: asked.append(q) or False)
    assert len(asked) == 2 and "휴식 자세" in asked[0] and "토크" in asked[1]
    assert "disable" not in arm.names() and np.allclose(arm.q, [0, 30, -30, 0, 20, 0])


def test_ctrl_c_exit_goes_to_rest_after_enter():
    arm = FakeArm()
    b = bridge(arm)
    b.start(confirm=lambda: True)
    b.shutdown(rest_q_deg=REST, disable=True, auto_rest=False, ask=lambda q: True)
    assert np.allclose(arm.q, clamp_joints(REST)) and arm.names()[-2:] == ["disable", "close"]


def test_joint_limit_margin_clamps_target():
    arm = FakeArm(q0=(0, 30, -30, 0, 66, 0))
    b = bridge(arm)
    b.start(confirm=lambda: True)
    assert b.set_track_target(np.radians([0, 30, -30, 0, 69, 0]), 0.0) == "clamped"
    assert np.isclose(b.last_accepted[4], 67.0)
    b.shutdown(rest_q_deg=None, disable=False)


def test_live_fault_stops_sending_and_skips_rest_move():
    arm = FakeArm()
    b = bridge(arm)
    b.start(confirm=lambda: True)
    assert wait_for(lambda: "send" in arm.names())
    arm.status = 0x07
    assert wait_for(lambda: b.faulted)
    n = arm.names().count("send")
    time.sleep(0.05)
    assert arm.names().count("send") == n
    assert b.set_track_target(np.radians(arm.q), 0.0) == "fault"
    b.shutdown(rest_q_deg=REST, disable=True, ask=lambda q: False)
    assert "disable" not in arm.names()                              # 미도착 + 확인 거부 → 토크 유지


def test_stale_feedback_faults_live():
    arm = FakeArm()
    b = bridge(arm, cfg=dict(feedback_stale_s=0.1))
    b.start(confirm=lambda: True)
    arm.stamp = 123.0                                   # 이후 SDK 수신 시각이 바뀌지 않음
    assert wait_for(lambda: b.faulted) and "no robot feedback" in b.fault
    b.shutdown(rest_q_deg=REST, disable=True, ask=lambda q: False)


def test_nan_gripper_keeps_previous_gripper_target():
    arm = FakeArm()
    b = bridge(arm)
    b.start(confirm=lambda: True)
    q = np.radians(arm.q)
    assert b.set_track_target(q, 0.5) == "ok" and np.isclose(b.g_target, 35.0)
    assert b.set_track_target(q, float("nan")) == "ok" and np.isclose(b.g_target, 35.0)
    assert b.set_track_target(q * np.nan, 0.5) == "invalid"
    b.shutdown(rest_q_deg=None, disable=False)


def test_estop_key_calls_controller_estop():
    arm = FakeArm()
    b = bridge(arm)
    b.start(confirm=lambda: True)
    b.estop()
    assert "estop" in arm.names() and b.faulted
    b.shutdown(rest_q_deg=None, disable=True, ask=lambda q: True)
    assert arm.names()[-2:] == ["disable", "close"]


def test_echo_driver_runs_live_logic_without_hardware():
    echo = EchoPiper()
    b = PiperBridge(echo, rcfg(), live=True, log=lambda *_: None)
    b.start(confirm=lambda: True)
    assert b.move_to([5, 40, -40, 0, 20, 0], 35.0) and b.wait_arrival() and b.ready and echo.sent > 0
    b.shutdown(rest_q_deg=REST, disable=True)
    assert not echo.enabled


# ---------------------------------------------------------------- 시뮬 FK 검사
def _model():
    return mujoco.MjModel.from_xml_path(str(CFG.resolve(CFG.robot.mjcf)))


def test_workspace_uses_robot_base_frame():
    model, a = _model(), CFG.arms.right
    kin = MjKinematics(None, a.joints, a.ee_site, model=model)
    ws = TcpWorkspace(model, "right_base_link", robot_config(CFG)["workspace_base"])
    ok, p = ws.check(kin, np.asarray(a.home_q))
    assert ok and 0.3 < p[0] < 0.5 and abs(p[1]) < 0.1 and 0.05 < p[2] < 0.3
    ok_low, p_low = ws.check(kin, np.radians([0, 120, -30, 0, 60, 0]))   # 팔을 테이블 아래로 뻗음
    assert not ok_low and p_low[2] < 0.05


def test_path_checker_on_real_start_home_rest_and_into_table():
    model, a = _model(), CFG.arms.right
    pc = PathChecker(model, a.joints, "right_base_link", a.ee_site, 0.03)
    start = [-4.084, 0.0, 0.0, 3.049, 18.545, -6.569]                    # can_slave 실측 (2026-11-30)
    home = np.degrees(a.home_q)
    assert pc(start, home)[0] and pc(home, REST)[0]
    ok, info = pc(home, [0, 120, -30, 0, 60, 0])
    assert not ok and "경로 최저 높이" in info


# ---------------------------------------------------------------- 앱 연결 (녹화 재생 + echo)
def test_app_dry_replay_with_echo_robot(tmp_path):
    from handdata.apps.mono_realsense import main
    if not (ROOT / "assets/hand_landmarker.task").exists() or not SESSION.exists():
        pytest.skip("MediaPipe 모델 또는 녹화 세션 없음")
    run = main(["--config", str(ROOT / "configs/mono_d415_piper_real.yaml"), "--replay", str(SESSION),
                "--hand-model", str(SESSION / "hand_model.json"), "--method", "palm-fist", "--sim",
                "--headless", "--robot", "dry", "--robot-can", "none", "--max-frames", "45",
                "--set", "robot_real.travel_speed_dps=300", "robot_real.travel_acc_dps2=5000",
                "--out", str(tmp_path)])
    s = json.loads((run / "session.json").read_text(encoding="utf-8"))
    assert s["status"] == "finished" and s["robot"]["mode"] == "dry" and s["robot"]["can"] == "none"
    assert s["summary"]["robot"]["sent_ticks"] == 0
    z = np.load(run / "poses.npz")
    for key in ("robot_result", "robot_q_target_deg", "robot_q_cmd_deg", "robot_tcp_base", "robot_mode"):
        assert key in z.files
    assert z["robot_q_target_deg"].shape == (45, 6)


@pytest.mark.parametrize("extra, message", [
    (["--robot", "dry"], "--robot needs --sim"),
    (["--sim", "--robot", "live", "--replay", "x"], "cannot run on a replay"),
    (["--sim", "--robot", "live", "--serial", "1", "--headless"], "manual Space start"),
])
def test_app_robot_argument_guards(extra, message, capsys):
    from handdata.apps.mono_realsense import main
    args = ["--wrist-middle", "0.09"] + extra
    if "--replay" not in extra and "--serial" not in extra:
        args += ["--serial", "1"]
    with pytest.raises(SystemExit):
        main(args)
    assert message in capsys.readouterr().err


# ---------------------------------------------------------------- 그리퍼 (팔별 범위, 측정 도구)
def test_gripper_mapping_is_per_arm():
    from handdata.robot.piper_real import gripper_g, gripper_mm
    cfg = load_config(ROOT / "configs/bimanual_d435i_piper_real.yaml")
    right, left = robot_config(cfg, "right"), robot_config(cfg, "left")
    assert gripper_mm(1.0, right) == 83 and gripper_mm(1.0, left) == 83 and gripper_mm(0.0, right) == 0
    assert np.isclose(gripper_g(41.5, right), 0.5) and np.isclose(gripper_g(gripper_mm(.3, left), left), .3)
    with pytest.raises(KeyError):
        robot_config({"robot_real": {"arms": {"left": {"max_joint_speed_dps": 90}}}}, "left")


def test_bridge_uses_arm_gripper_range_and_rejects_out_of_range():
    arm = FakeArm()
    b = bridge(arm, cfg=dict(gripper_open_mm=100.0))
    b.start(confirm=lambda: True)
    assert b.set_track_target(np.radians(arm.q), 1.0) == "ok" and np.isclose(b.g_target, 100.0)
    assert wait_for(lambda: abs(arm.g - 100.0) < 1e-6, 3.0)
    b.shutdown(rest_q_deg=None, disable=False)
    with pytest.raises(RobotAbort, match="그리퍼 범위"):
        bridge(FakeArm(), cfg=dict(gripper_open_mm=120.0)).start(confirm=lambda: True)


def _fake_gripper(limit_lo, limit_hi):
    state = {"mm": 30.0}
    def send(mm):
        state["mm"] = float(np.clip(mm, limit_lo, limit_hi))
    return send, (lambda: state["mm"]), state


def test_gripper_ramp_follows_and_stops_at_mechanical_end():
    from handdata.apps.piper_gripper import ramp
    send, read, st = _fake_gripper(0.0, 100.0)
    cmd, log = ramp(send, read, 30.0, 0.0, speed_mm_s=500, dt=0.002, stall_sec=0.05)
    assert cmd == 0.0 and st["mm"] == 0.0
    send, read, st = _fake_gripper(0.0, 62.0)                     # 62 mm 에서 기계적 끝
    cmd, log = ramp(send, read, 0.0, 100.0, speed_mm_s=500, dt=0.002, stall_sec=0.05)
    assert 62.0 < cmd < 100.0 and st["mm"] == 62.0
    assert max(abs(b - a) for (a, _), (b, _) in zip(log, log[1:])) <= 500 * 0.002 + 1e-9   # 명령이 튀지 않음
    # 실측이 바로 막히는 그리퍼 (2026-11-30 실측: 84 mm 끝): 명령이 실측보다 4 mm 앞서면 바로 멈춤
    send, read, st = _fake_gripper(0.0, 84.4)
    cmd, log = ramp(send, read, 0.0, 100.0, speed_mm_s=15, dt=0.02, stall_sec=5.0)
    assert cmd <= 84.4 + 4.0 + 15 * 0.02 and st["mm"] == 84.4
