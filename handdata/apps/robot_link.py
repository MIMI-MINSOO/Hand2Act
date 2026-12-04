"""시뮬 teleop 앱 ↔ 실제 PiPER (robot.piper_real). 한 팔(mono_realsense)·양팔(bimanual_realsense) 공통.

시작: 팔마다 연결·점검(prepare) → (live) 전체 계획을 보여 주고 'yes' 한 번 → 팔마다 enable·CAN 모드 확인
      → 홈 자세로 함께 이동(경로 검사) → 시뮬 팔을 실제 관절각에 맞춤.
매 프레임: 시뮬 팔 명령(arm.q, arm.g)을 팔별 검사(작업공간·IK) + 양팔 거리 검사 후 실제 목표로.
      받지 않은 목표는 시뮬 팔을 마지막으로 보낸 자세로 되돌리고 그 자리에서 다시 anchor.
종료: q 면 모두 휴식 자세로 함께 이동 후 토크 끔, Ctrl+C·오류면 그 자리 정지 후 확인 (shutdown_bridges).
"""

from __future__ import annotations

import numpy as np

from ..robot.piper_real import (ArmPairGuard, EchoPiper, PathChecker, PiperBridge, RobotAbort, SdkPiper,
                                TcpWorkspace, clamp_joints, confirm_terminal, gripper_g, robot_config,
                                shutdown_bridges, wait_bridges)

SEND_STATES = ("ok", "anchor", "grip_hold")       # ArmTeleop/HandChannel 상태 중 목표를 보낼 것


class RobotLink:
    """팔 하나: 시뮬 팔 + 브리지 + 작업공간."""

    def __init__(self, side, arm, bridge, workspace, rcfg, can):
        self.side, self.arm, self.bridge, self.workspace, self.rcfg, self.can = side, arm, bridge, workspace, rcfg, can
        self.result, self.tcp = "hold", np.full(3, np.nan)

    def sync_sim(self):
        """시뮬 팔 = 마지막으로 받아들인 실제 목표 (다음 IK 도 여기서 출발)."""
        self.arm.q = self.arm.kin.clamp(np.radians(self.bridge.last_accepted))

    def revert(self):
        self.sync_sim()
        self.arm.reanchor()


def start_robots(mode, cfg, sim, cans: dict, stack, session, exit_info, *, ready=None, keep_enabled=False,
                 log=print) -> dict:
    """cans: {side: CAN 이름 | None(설정값) | 'none'(하드웨어 없음, dry 만)} → {side: RobotLink}."""
    live = mode == "live"
    links = {}
    for side, can in cans.items():
        rcfg = robot_config(cfg, side)
        can = can or rcfg["can"]
        if live and can == "none":
            raise RobotAbort("CAN 'none' 은 dry 에서만")
        acfg = cfg.arms[side]
        path = PathChecker(sim.model, acfg.joints, rcfg["base_body"], acfg.ee_site, rcfg["travel_min_z"])
        driver = EchoPiper() if can == "none" else SdkPiper(can)
        bridge = PiperBridge(driver, rcfg, live=live, path_check=path, log=log,
                             name=side if len(cans) > 1 else "")
        links[side] = RobotLink(side, sim.arms[side], bridge, TcpWorkspace(sim.model, rcfg["base_body"],
                                                                           rcfg["workspace_base"]), rcfg, can)
    rest = {l.bridge: l.rcfg["rest_q_deg"] for l in links.values()}
    disable = {l.bridge: l.rcfg["disable_on_exit"] and not keep_enabled for l in links.values()}
    # 예외·Ctrl+C·q 어느 쪽으로 끝나도 실행됨 (ExitStack: 시뮬 창보다 먼저). q 로 끝날 때만 자동 휴식 이동
    stack.callback(lambda: shutdown_bridges([l.bridge for l in links.values()], rest, disable,
                                            auto_rest=exit_info["normal"]))
    first = next(iter(links.values()))
    ready = ready or first.rcfg["ready"]
    if ready == "home":
        for l in links.values():
            ok, tcp = l.workspace.check(l.arm.kin, l.arm.home)
            if not ok:
                raise RobotAbort(f"{l.side} 시뮬 home TCP {np.round(tcp, 3).tolist()} m 가 작업공간 밖")
    for l in links.values():
        l.bridge.prepare()
    if live:
        if not confirm_terminal(_plan_text(links, ready))():
            raise RobotAbort("사용자가 시작을 취소함")
    engaged = []
    try:
        for l in links.values():
            l.bridge.engage()
            engaged.append(l)
    except RobotAbort:
        for l in engaged:
            l.bridge.release_unmoved()
        raise
    if ready == "home":
        for l in links.values():
            if not l.bridge.move_to(np.degrees(l.arm.home), l.rcfg["gripper_open_mm"]):
                raise RobotAbort(f"{l.side} 홈 자세 이동 경로가 검사를 통과하지 못함: 팔을 옮기거나 --robot-ready current")
        eta = max(l.bridge.travel_eta() for l in links.values())
        log(f"[robot] 홈 자세로 이동 중 (약 {eta:.0f} s) ...")
        done = wait_bridges([l.bridge for l in links.values()])
        bad = [l.side for l in links.values() if not done[l.bridge]]
        if bad:
            raise RobotAbort("홈 자세 도착 실패: " + ", ".join(
                f"{s} ({links[s].bridge.mode}{': ' + links[s].bridge.fault if links[s].bridge.fault else ''})" for s in bad))
    for l in links.values():
        l.sync_sim()
        l.arm.g = gripper_g(l.bridge.g_target, l.rcfg)
    sim._init_pose()
    arms = {}
    for l in links.values():
        st = l.bridge.start_state
        arms[l.side] = {
            "can": l.can, "sdk": l.bridge.d.version(), "start_q_deg": st.q_deg.tolist(),
            "start_gripper_mm": st.gripper_mm, "start_status": st.status_name,
            "start_end_pose_mm_deg": st.end_pose.tolist(), "start_drivers": l.bridge.start_drivers,
            "home_q_deg": np.degrees(l.arm.home).tolist(), "synced_sim_q_deg": np.degrees(l.arm.q).tolist(),
            "config": l.rcfg}
    session["robot"] = {"mode": mode, "ready": ready, "arms": arms,
                        "joint_mapping": "sim joint rad -> deg, same zero/direction as piper_sdk (agx_arm_urdf)",
                        "gripper_mapping": "g in [0,1] -> gripper_closed_mm + g * (gripper_open_mm - gripper_closed_mm)"}
    if len(links) == 1:                      # 한 팔 세션 호환 (session.robot.can)
        session["robot"].update(can=first.can, sdk=arms[first.side]["sdk"], config=first.rcfg)
    for l in links.values():
        l.bridge.log(f"[robot] {mode} 준비 완료: sim 팔 = 실제 관절 {np.round(np.degrees(l.arm.q), 1).tolist()} deg")
    return links


def _plan_text(links, ready):
    r = next(iter(links.values())).rcfg
    arms = " · ".join(f"{l.side} = {l.can}" for l in links.values())
    plan = (f"enable → 시뮬 홈 자세로 천천히 이동 (관절 ≤ {r['travel_speed_dps']:.0f} deg/s, 출발 전 경로 검사)"
            if ready == "home" else "enable → 현재 자세 유지 (시뮬을 실제 자세에 맞춤)")
    pair = ("" if len(links) < 2 else
            f"\n  - 두 팔 사이 거리 < {r['pair_min_dist_m']:.2f} m 가 되는 목표는 보내지 않음" if r["pair_min_dist_m"] else
            "\n  - 두 팔 충돌 검사 꺼짐 (pair_min_dist_m: 0): 두 팔이 가까워지지 않게 조작하세요")
    return (f"\n{'=' * 72}\n  실제 PiPER 를 움직입니다 ({arms}).\n"
            f"  - 비상정지 스위치를 손 닿는 곳에 두고 팔 작업 반경을 비우세요\n"
            f"  - {plan}\n"
            f"  - 손 추종은 SPACE 로 시작/정지 (정지 중 팔은 마지막 목표에서 멈춤)\n"
            f"  - E: 컨트롤러 비상정지 · q: 종료 (휴식 자세로 이동 → 도착하면 토크 끔)\n"
            f"  - Ctrl+C: 그 자리에서 정지 (휴식 이동·토크 끄기는 터미널에서 확인 후)\n"
            f"  - 추종 관절 속도 ≤ {r['max_joint_speed_dps']:.0f} deg/s, TCP 작업공간(base, m) {r['workspace_base']}"
            f"{pair}\n{'=' * 72}\n  진행하려면 yes 입력: ")


def _precheck(link, enabled, state):
    """→ ('go', tcp) 이면 보낼 후보. 아니면 (결과, tcp)."""
    b, arm = link.bridge, link.arm
    if b.mode == "travel" or (b.mode == "track" and not b.ready):
        if not b.poll_arrival():                      # 홈/휴식 이동 중 (또는 멈춘 뒤 출발 대기)
            return "travel", link.workspace.check(arm.kin, arm.q)[1]
        link.revert()
    if b.faulted:
        arm.reanchor()
        return "fault", link.workspace.check(arm.kin, arm.q)[1]
    ok_ws, tcp = link.workspace.check(arm.kin, arm.q)
    if not (enabled and state in SEND_STATES):
        return "hold", tcp
    if arm.ik is not None and not arm.ik.converged and arm.ik.pos_err > float(b.c["max_ik_err_m"]):
        link.revert()
        return b.note("ik"), link.workspace.check(arm.kin, arm.q)[1]
    if not ok_ws:
        link.revert()
        return b.note("workspace"), link.workspace.check(arm.kin, arm.q)[1]
    return "go", tcp


def _commit(link, tcp):
    result = link.bridge.set_track_target(link.arm.q, link.arm.g)
    if result == "clamped":                          # 관절 한계 여유로 잘린 만큼 시뮬도 같은 자세로
        link.sync_sim()
    elif result in ("jump", "lag", "invalid"):
        link.revert()
        tcp = link.workspace.check(link.arm.kin, link.arm.q)[1]
    return result, tcp


def command_robot(link, enabled, state):
    """한 팔: 시뮬 팔 명령 → 실제 목표. → 결과 문자열 ('ok', 'hold', 'jump', ...)."""
    result, tcp = _precheck(link, enabled, state)
    if result == "go":
        result, tcp = _commit(link, tcp)
    link.result, link.tcp = result, tcp
    return result


def command_robots(links, guard, enabled: dict, states: dict) -> dict:
    """양팔: 팔별 검사 후, 두 팔 거리 검사 (새 목표끼리·새 목표와 상대 팔 현재 목표 모두) 통과 시 전송."""
    pre = {s: _precheck(l, enabled[s], states[s]) for s, l in links.items()}
    go = [s for s, (r, _) in pre.items() if r == "go"]
    if go and guard is not None:
        new = {s: clamp_joints(np.degrees(links[s].arm.q), float(links[s].bridge.c["joint_margin_deg"]))
               for s in links}
        old = {s: links[s].bridge.last_accepted for s in links}
        combos = [{s: (new[s] if s in go else old[s]) for s in links}]
        if len(go) == 2:                             # 한쪽 목표만 받아들여지는 경우까지
            combos += [{go[0]: new[go[0]], go[1]: old[go[1]]}, {go[0]: old[go[0]], go[1]: new[go[1]]}]
        if not all(guard.ok(c)[0] for c in combos):
            for s in go:
                links[s].revert()
                pre[s] = (links[s].bridge.note("pair"), links[s].workspace.check(links[s].arm.kin, links[s].arm.q)[1])
            go = []
    out = {}
    for s, l in links.items():
        result, tcp = _commit(l, pre[s][1]) if s in go else pre[s]
        l.result, l.tcp = result, tcp
        out[s] = result
    return out


def pair_guard(cfg, sim, links):
    """양팔 거리 검사. robot_real.pair_min_dist_m 이 0(또는 없음)이면 None (검사 안 함)."""
    r = next(iter(links.values())).rcfg
    if len(links) < 2 or not r["pair_min_dist_m"]:
        return None
    arms = {s: (cfg.arms[s].joints, l.rcfg["base_body"], cfg.arms[s].ee_site) for s, l in links.items()}
    return ArmPairGuard(sim.model, arms, r["pair_min_dist_m"], r["pair_base_spacing_m"])


def robot_fields(links, suffix: bool) -> dict:
    """poses.npz 에 넣을 로봇 기록 (양팔은 _right/_left)."""
    out = {}
    for s, l in links.items():
        snap = dict(l.bridge.snapshot(), robot_result=l.result, robot_tcp_base=l.tcp.copy())
        out.update({(f"{k}_{s}" if suffix else k): v for k, v in snap.items()})
    return out


def any_faulted(links):
    return any(l.bridge.faulted for l in links.values())


def all_ready(links):
    return all(l.bridge.ready for l in links.values())
