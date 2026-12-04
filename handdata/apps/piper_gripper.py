"""실제 PiPER 그리퍼만 점검·보정 (팔 관절은 켜지 않음). piper_sdk GripperCtrl 만 사용.

    .venv/bin/python -m handdata.apps.piper_gripper test --can can_slave   # 실제 닫힘·열림 범위 측정
    .venv/bin/python -m handdata.apps.piper_gripper zero --can can_master  # 손으로 닫은 위치를 0점으로

test: 'yes' 확인 → 그리퍼 enable(현재 개구 유지) → 천천히(15 mm/s) 0 mm 까지 닫고 → 100 mm 쪽으로 열면서
      실측이 더 이상 따라오지 않는 곳(멈춘 곳)에서 멈춤 → 시작 개구로 돌아옴 → 시작 때 꺼져 있었으면 다시 끔.
      닫힘·열림에서 실측값을 알려 주고 gripper_closed_mm / gripper_open_mm 추천값을 출력.
zero: 그리퍼를 끄고(0x00) → 손으로 집게를 끝까지 닫은 채 Enter → 현재 위치를 0점으로 (GripperCtrl 0xAE,
      SDK demo piper_set_gripper_zero.py 와 같은 명령) → 새 실측 출력. 로봇에 저장되는 보정값이 바뀜.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from ..robot.piper_real import GRIPPER_MAX_MM


def _connect(can):
    from piper_sdk import C_PiperInterface_V2
    p = C_PiperInterface_V2(can, judge_flag=True)
    p.ConnectPort(piper_init=False)
    time.sleep(0.5)
    return p


def _state(p):
    g = p.GetArmGripperMsgs().gripper_state
    return g.grippers_angle / 1000.0, bool(g.foc_status.driver_enable_status), bool(g.foc_status.driver_error_status)


def _ask_yes(msg) -> bool:
    if not sys.stdin.isatty():
        print("터미널이 아니라 확인을 받을 수 없음 → 취소", flush=True)
        return False
    print(msg, flush=True)
    try:
        return sys.stdin.readline().strip().lower() == "yes"
    except (KeyboardInterrupt, EOFError):
        return False


def ramp(send, read, start, goal, speed_mm_s=15.0, dt=0.02, stall_mm=0.3, stall_sec=0.6, lead_mm=4.0):
    """명령을 start→goal 로 천천히. 명령이 실측보다 lead_mm 넘게 앞서거나, 실측이 stall_sec 동안
    거의 안 바뀌면 멈춤 (기계적 끝에서 계속 밀지 않게). 2026-11-30: 100 mm 명령이 84 mm 끝을 1 s 밀었음.

    → (마지막 명령, 실측 기록). send(mm), read() -> mm 는 호출자가 줌 (테스트에서 가짜로 바꿈).
    """
    cmd, step = float(start), float(np.sign(goal - start)) * speed_mm_s * dt
    log, still_since, last = [], None, read()
    while (goal - cmd) * np.sign(step) > 0 if step else False:
        cmd = goal if abs(goal - cmd) <= abs(step) else cmd + step
        send(cmd)
        time.sleep(dt)
        m = read()
        log.append((cmd, m))
        if abs(cmd - m) > lead_mm:                          # 명령이 실측보다 lead_mm 넘게 앞섬 → 끝에 닿음
            break
        if abs(m - last) < stall_mm * dt / 0.1:             # 0.1 s 당 stall_mm 미만으로 움직이면 정지 중
            still_since = still_since or time.monotonic()
            if time.monotonic() - still_since > stall_sec and abs(cmd - m) > 2.0:
                break                                       # 명령은 가는데 실측이 멈춤 → 기계적 끝
        else:
            still_since = None
        last = m
    return cmd, log


def test(can, speed):
    p = _connect(can)
    try:
        mm0, en0, err0 = _state(p)
        print(f"[{can}] 그리퍼 {mm0:.1f} mm, enabled {en0}, error {err0}")
        if not _ask_yes(f"[{can}] 그리퍼만 천천히 닫았다가(0 mm) 끝까지 엽니다 (팔 관절은 꺼진 채). "
                        f"집게 사이에 손·물체가 없게 하고 yes 입력: "):
            return None
        p.SetSDKGripperRangeParam(0.0, GRIPPER_MAX_MM / 1000.0)
        effort = 1000
        send = lambda mm: p.GripperCtrl(int(round(mm * 1000)), effort, 0x01, 0)
        read = lambda: _state(p)[0]
        for _ in range(5):                                  # enable, 목표 = 현재 개구
            send(mm0)
            time.sleep(0.05)
        _, close_log = ramp(send, read, mm0, 0.0, speed)
        time.sleep(1.0)
        closed = read()
        cmd, open_log = ramp(send, read, 0.0, GRIPPER_MAX_MM, speed)
        time.sleep(1.0)
        opened = read()
        stalled = cmd < GRIPPER_MAX_MM - 1e-6 or opened < cmd - 2.0
        if stalled:                                         # 끝에 눌러 붙지 않게 실측 위치로
            send(opened)
        ramp(send, read, opened, mm0, speed)
        if not en0:
            p.GripperCtrl(int(round(mm0 * 1000)), effort, 0x00, 0)
        rec_open = np.floor(opened - (1.0 if stalled else 0.0))
        print(f"[{can}] 0 mm 명령 → 실측 {closed:.1f} mm | 열기: "
              + (f"명령 {cmd:.1f} mm 에서 실측 {opened:.1f} mm 에 멈춤 (기계적 끝)" if stalled
                 else f"{GRIPPER_MAX_MM:.0f} mm 명령 → 실측 {opened:.1f} mm"))
        if closed > 1.0:
            print(f"[{can}] ⚠ 닫힘 명령에서 {closed:.1f} mm: 실제로 덜 닫히면 0점 문제 → zero 로 보정")
        print(f"[{can}] 추천: gripper_closed_mm 0, gripper_open_mm {rec_open:.0f}")
        return {"closed_mm": closed, "open_mm": opened, "stalled": stalled, "recommend_open_mm": float(rec_open)}
    finally:
        p.DisconnectPort()


def zero(can):
    p = _connect(can)
    try:
        mm0, en0, err0 = _state(p)
        print(f"[{can}] 그리퍼 {mm0:.1f} mm, enabled {en0}, error {err0}")
        if not _ask_yes(f"[{can}] 그리퍼를 끄고(힘 풀림), 손으로 닫은 위치를 0점으로 저장합니다. 진행하려면 yes: "):
            return None
        p.GripperCtrl(0, 1000, 0x00, 0)                     # 끔 → 손으로 움직일 수 있음
        time.sleep(1.5)
        print(f"[{can}] 이제 손으로 집게를 끝까지 닫고 그대로 잡은 채 Enter (취소: Ctrl+C)", flush=True)
        try:
            sys.stdin.readline()
        except KeyboardInterrupt:
            print("취소 (0점 안 바뀜)")
            return None
        before = _state(p)[0]
        p.GripperCtrl(0, 1000, 0x00, 0xAE)                  # 현재 위치 = 0점
        time.sleep(1.0)
        after = _state(p)[0]
        print(f"[{can}] 0점 설정: 실측 {before:.1f} → {after:.1f} mm (0 근처면 정상). 손을 놓아도 됩니다.")
        print(f"[{can}] 다음: test 로 열림 최대값을 다시 재서 gripper_open_mm 조정")
        return {"before_mm": before, "after_mm": after}
    finally:
        p.DisconnectPort()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["test", "zero"])
    p.add_argument("--can", required=True)
    p.add_argument("--speed", type=float, default=15.0, help="test 의 개폐 속도 [mm/s]")
    a = p.parse_args(argv)
    return test(a.can, a.speed) if a.action == "test" else zero(a.can)


if __name__ == "__main__":
    main()
