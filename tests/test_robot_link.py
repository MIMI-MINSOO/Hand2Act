"""시뮬 앱 ↔ 실제 PiPER 연결 (하드웨어 없이 echo 드라이버): 양팔 거리 검사, 되돌림, 양손 앱 dry 재생."""

import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pytest

from handdata.apps.robot_link import command_robots, pair_guard, start_robots
from handdata.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs/bimanual_d435i_piper_real.yaml"
SESSION = ROOT / "shared/depth_eval/mono_20261130_190255_mggba0pp"
needs_piper = pytest.mark.skipif(not (ROOT / "assets/piper/piper_dual.xml").exists(), reason="PiPER assets missing")


@pytest.fixture
def two_arms():
    from handdata.apps.teleop import SimScene
    cfg = load_config(CFG_PATH, ["robot_real.travel_speed_dps=600", "robot_real.travel_acc_dps2=20000",
                                 "robot_real.pair_min_dist_m=0.12"])          # 거리 검사 켠 상태로 시험
    sim = SimScene(cfg, ["right", "left"], physics=False, show_viewer=False)
    with ExitStack() as stack:
        exit_info, session = {"normal": True}, {}
        links = start_robots("dry", cfg, sim, {"right": "none", "left": "none"}, stack, session, exit_info,
                             ready="current", log=lambda *_: None)
        yield cfg, sim, links, pair_guard(cfg, sim, links), session


@needs_piper
def test_start_reports_both_arms_with_their_can(two_arms):
    cfg, sim, links, guard, session = two_arms
    assert set(session["robot"]["arms"]) == {"right", "left"} and guard is not None
    assert links["right"].rcfg["base_body"] == "right_base_link" and links["left"].rcfg["base_body"] == "left_base_link"
    assert links["right"].bridge.name == "right"


@needs_piper
def test_pair_guard_rejects_arms_meeting_and_reverts_both(two_arms):
    cfg, sim, links, guard, _ = two_arms
    before = {s: l.arm.q.copy() for s, l in links.items()}
    # 두 팔 모두 home 에서 가운데로 (j1 ±35°) → 링크 사이 2.6 cm
    links["right"].arm.q = np.asarray(cfg.arms.right.home_q) + np.radians([35, 0, 0, 0, 0, 0])
    links["left"].arm.q = np.asarray(cfg.arms.left.home_q) + np.radians([-35, 0, 0, 0, 0, 0])
    for l in links.values():                                  # 현재 목표 = home
        l.bridge.target = l.bridge.last_accepted = np.degrees(np.asarray(cfg.arms[l.side].home_q))
    res = command_robots(links, guard, {"right": True, "left": True}, {"right": "ok", "left": "ok"})
    assert res == {"right": "pair", "left": "pair"}
    for s, l in links.items():
        assert np.allclose(l.arm.q, np.radians(l.bridge.last_accepted), atol=1e-9)
    del before


@needs_piper
def test_one_arm_moving_into_the_other_is_rejected_but_far_moves_pass(two_arms):
    cfg, sim, links, guard, _ = two_arms
    home = {s: np.asarray(cfg.arms[s].home_q) for s in links}
    right_in = home["right"] + np.radians([35, 0, 0, 0, 0, 0])                 # 오른팔은 이미 가운데 (작업공간 안)
    links["right"].bridge.target = links["right"].bridge.last_accepted = np.degrees(right_in)
    links["right"].bridge.cmd = np.degrees(right_in)
    links["right"].arm.q = right_in.copy()
    links["left"].bridge.target = links["left"].bridge.last_accepted = np.degrees(home["left"])
    links["left"].bridge.cmd = np.degrees(home["left"])
    links["left"].arm.q = home["left"] + np.radians([-35, 0, 0, 0, 0, 0])      # 왼팔도 가운데로 → 부딪힘
    res = command_robots(links, guard, {"right": True, "left": True}, {"right": "hold", "left": "ok"})
    assert res["left"] == "pair" and res["right"] == "hold"
    assert np.allclose(links["left"].arm.q, home["left"])                      # 시뮬 왼팔도 되돌림
    links["left"].arm.q = home["left"] + np.radians([3, 0, 0, 0, 0, 0])         # 바깥쪽으로 조금 → 통과
    res = command_robots(links, guard, {"right": True, "left": True}, {"right": "hold", "left": "ok"})
    assert res["left"] == "ok"


@needs_piper
def test_bimanual_app_dry_replay_drives_two_echo_arms(tmp_path):
    from handdata.apps import bimanual_realsense as bi
    if not (ROOT / "assets/hand_landmarker.task").exists() or not SESSION.exists():
        pytest.skip("MediaPipe 모델 또는 녹화 세션 없음")
    run = bi.main(["--config", str(CFG_PATH), "--replay", str(SESSION), "--hand-model", str(SESSION / "hand_model.json"),
                   "--kinematic", "--headless", "--max-frames", "60", "--no-report",
                   "--robot", "dry", "--robot-can-right", "none", "--robot-can-left", "none",
                   "--set", "robot_real.travel_speed_dps=300", "robot_real.travel_acc_dps2=5000",
                   "--out", str(tmp_path)])
    s = json.loads((run / "session.json").read_text(encoding="utf-8"))
    assert s["status"] == "finished" and s["robot"]["mode"] == "dry"
    assert {a["can"] for a in s["robot"]["arms"].values()} == {"none"}
    assert set(s["summary"]["robot"]) == {"right", "left"}
    assert all(r["sent_ticks"] == 0 for r in s["summary"]["robot"].values())
    z = np.load(run / "poses.npz")
    for key in ("robot_result_right", "robot_result_left", "robot_q_target_deg_right", "robot_q_meas_deg_left"):
        assert key in z.files
    assert z["robot_q_target_deg_left"].shape == (60, 6)


def test_bimanual_live_guards(capsys):
    from handdata.apps import bimanual_realsense as bi
    with pytest.raises(SystemExit):
        bi.main(["--replay", "x", "--hand-model", "h.json", "--robot", "live"])
    assert "--robot live needs a live camera" in capsys.readouterr().err


def test_mujoco_label_is_cut_to_99_bytes_without_breaking_characters():
    from handdata.apps.teleop import mj_label
    long = "ROBOT R:LIVE track 0.5d ok  ROBOT L:LIVE track 0.4d ok | " + "R:RUN FIST: OPEN thumb 0.31 " * 5
    assert len(mj_label(long).encode()) <= 99 and long.startswith(mj_label(long))
    korean = "FAULT: 로봇이 명령을 따라오지 않음 " * 6
    out = mj_label(korean)
    assert len(out.encode()) <= 99 and korean.startswith(out)        # 한글 중간에서 잘려도 깨진 글자 없음


@needs_piper
def test_short_status_is_ascii_and_short_in_every_mode(two_arms):
    cfg, sim, links, guard, _ = two_arms
    b = links["right"].bridge
    texts = [b.short_status()]
    b.move_to(np.degrees(np.asarray(cfg.arms.right.home_q)))
    texts.append(b.short_status())
    b._set_fault("로봇이 명령을 따라오지 않음 (명령-실측 9.0 deg > 8)")
    texts.append(b.short_status())
    b.estop()
    texts.append(b.short_status())
    for t in texts:
        assert t.isascii() and len(t) <= 24, t


@needs_piper
def test_bimanual_status_label_with_robots_fits_mujoco_limit(monkeypatch, tmp_path):
    """창 없는 시험에서는 set_status 가 바로 반환해서 99바이트 제한을 못 잡았음 (2026-11-30 bi-dry 크래시)."""
    from handdata.apps import bimanual_realsense as bi
    from handdata.apps import teleop
    if not (ROOT / "assets/hand_landmarker.task").exists() or not SESSION.exists():
        pytest.skip("MediaPipe 모델 또는 녹화 세션 없음")
    seen = []
    monkeypatch.setattr(teleop.SimScene, "set_status", lambda self, text: seen.append(teleop.mj_label(text)) or
                        seen.append(text))
    bi.main(["--config", str(CFG_PATH), "--replay", str(SESSION), "--hand-model", str(SESSION / "hand_model.json"),
             "--kinematic", "--headless", "--max-frames", "20", "--no-report",
             "--robot", "dry", "--robot-can-right", "none", "--robot-can-left", "none",
             "--set", "robot_real.travel_speed_dps=300", "robot_real.travel_acc_dps2=5000", "--out", str(tmp_path)])
    labels, raw = seen[0::2], seen[1::2]
    assert raw and all(r.startswith("ROBOT R:") for r in raw)             # 잘려도 로봇 상태가 앞에 남음
    assert all(len(lbl.encode()) <= 99 for lbl in labels)


@needs_piper
def test_pair_guard_is_off_in_the_real_config_and_spacing_shifts_distance():
    from handdata.apps.teleop import SimScene
    from handdata.robot.piper_real import ArmPairGuard, robot_config
    cfg = load_config(CFG_PATH)
    assert robot_config(cfg)["pair_min_dist_m"] == 0                    # 사용자 요청 (실물 간격이 더 넓음)
    sim = SimScene(cfg, ["right", "left"], physics=False, show_viewer=False)
    arms = {s: (cfg.arms[s].joints, f"{s}_base_link", cfg.arms[s].ee_site) for s in ("right", "left")}
    center = {"right": np.degrees(cfg.arms.right.home_q) + [35, 0, 0, 0, 0, 0],
              "left": np.degrees(cfg.arms.left.home_q) + [-35, 0, 0, 0, 0, 0]}
    sim_d = ArmPairGuard(sim.model, arms, 0.12).distance(center)
    spacing = ArmPairGuard(sim.model, arms, 0.12).sim_spacing
    wide = ArmPairGuard(sim.model, arms, 0.12, base_spacing=spacing + 0.20)
    assert abs(spacing - 0.466) < 0.01
    assert np.isclose(np.linalg.norm(wide.shift), 0.20) and abs(wide.shift[1]) > 0.199   # base 잇는 방향(y)으로 20 cm
    assert sim_d < 0.05 and wide.distance(center) > 0.12                # 시뮬 간격이면 거부, 실물 간격이면 통과


def test_real_config_grasps_with_four_fingers_and_has_no_thumb_pause():
    from handdata.apps import bimanual_realsense as bi
    from handdata.robot.palm_fist import FistGesture
    from tests.synthetic import camera, hand_model
    cfg = load_config(CFG_PATH)
    g = FistGesture(**cfg.teleop.fist)
    curled_thumb_out = [.40, .45, .30, .25, 0.0]                  # 네 손가락 굽힘 + 엄지 내밂 (thumb_fold 0)
    for k in range(10):
        g.update(k * .03, curled_thumb_out)
    assert g.closed                                              # 엄지를 안 접어도 닫힘
    old = FistGesture(close_mean=.22, open_mean=.14, min_finger=.08, thumb_fold=.45)
    for k in range(10):
        old.update(k * .03, curled_thumb_out)
    assert not old.closed                                        # 예전 기준은 엄지를 접어야 했음
    from handdata.apps.teleop import SimScene
    sim = SimScene(cfg, ["right", "left"], physics=False, show_viewer=False)
    ch = bi.HandChannel("right", cfg, camera(), hand_model(), sim.arms["right"], 15)
    assert not ch.thumb_enabled and ch.thumb_measure == "image" and ch.thumb.tuck == .25   # 엄지 정지 끔 (손을 빼서 정지)
    sim_cfg = load_config(ROOT / "configs/bimanual_d415_piper.yaml")      # 팀원 시뮬 설정은 그대로 켜짐
    assert bi.HandChannel("right", sim_cfg, camera(), hand_model(), sim.arms["right"], 15).thumb_enabled



@needs_piper
def test_lateral_axis_scale_moves_the_robot_more_sideways():
    from handdata.apps.teleop import SimScene
    from handdata.core.geometry import make_T
    cfg = load_config(CFG_PATH)
    sim = SimScene(cfg, ["right"], physics=False, show_viewer=False)
    arm = sim.arms["right"]
    R = np.asarray([[0, -1, 0], [-1, 0, 0], [0, 0, -1.]])               # [-y, -x, -z]: 카메라 -x → 로봇 +y
    T0 = make_T(np.eye(3), [0.0, 0.0, 0.3])
    arm.update(0.0, T0, 1.0, R, cfg.teleop)                              # anchor
    p0 = arm.target[0].copy() if arm.target else arm.kin.fk(arm.q)[0]
    for k in range(1, 60):                                               # 손을 카메라 -x 로 2 cm (필터 수렴까지)
        arm.update(k / 30, make_T(np.eye(3), [-0.02, 0.0, 0.3]), 1.0, R, cfg.teleop)
    dy = arm.target[0][1] - p0[1]
    assert np.isclose(dy, 0.02 * cfg.teleop.pos_scale * cfg.teleop.pos_axis_scale[1], atol=2e-3)   # 2 cm × 2 × 1.5


def test_image_thumb_measure_separates_hidden_and_visible_thumb_for_both_hands():
    from handdata.robot.palm_fist import ThumbPause, thumb_out_2d
    uv = np.zeros((21, 2))
    uv[0], uv[5], uv[9], uv[17] = (100, 200), (80, 120), (100, 115), (130, 125)   # 오른손 손등, 위에서 봄
    visible, hidden = uv.copy(), uv.copy()
    visible[4], hidden[4] = (50, 140), (95, 140)                   # 검지 바깥 / 손바닥 밑
    mirror = lambda q: q * [-1, 1] + [400, 0]                      # 왼손 = 좌우 반전
    for f in (lambda q: q, mirror):
        assert thumb_out_2d(f(visible)) > .45 and thumb_out_2d(f(hidden)) < .25
    edge = hidden.copy()
    edge[17] = (83, 121)                                           # 손날이 카메라를 향함 → 판단 안 함
    assert np.isnan(thumb_out_2d(edge))
    p = ThumbPause(tuck=.25, out=.45, straight=.18, dwell_sec=.4)
    for k in range(20):
        p.update(k * .033, .05, thumb_out_2d(hidden), 1.0)
    assert p.paused
    for k in range(20, 40):
        p.update(k * .033, .05, np.nan, 1.0)                        # NaN 은 상태를 바꾸지 않음
    assert p.paused
    for k in range(40, 60):
        p.update(k * .033, .05, thumb_out_2d(visible), 1.0)
    assert not p.paused


def test_thumb_release_allows_slightly_bent_fingers_only_when_configured():
    from handdata.robot.palm_fist import ThumbPause
    for release, expect_paused in ((None, True), (.35, False)):
        p = ThumbPause(tuck=.25, out=.45, straight=.18, dwell_sec=.4, release_straight=release)
        for k in range(20):
            p.update(k * .033, .10, 0.0, 1.0)                       # 편 손 + 엄지 숨김 → 정지
        assert p.paused
        for k in range(20, 40):
            p.update(k * .033, .28, .8, 1.0)                        # 살짝 굽은 손가락 + 엄지 내밂
        assert p.paused == expect_paused
