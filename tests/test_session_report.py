"""z report geometry, statistics, files; speed limit and edge hold."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from handdata.apps import session_report as sr
from handdata.config import load_config
from handdata.core.camera import Intrinsics
from handdata.core.geometry import apply_T, make_T, parse_axes
from handdata.core.landmarks import PALM
from tests.test_depth_compare import K, MODEL, hand_T, plane_depth, uv21

ROOT = Path(__file__).resolve().parents[1]


def make_session(run, n=12, depth=True, bimanual=False):
    run.mkdir()
    (run / "depth").mkdir()
    T_wc = make_T(np.diag([1., -1., -1.]), [0, 0, .8])            # camera 0.8 m above the table, looking down
    poses = [hand_T((0, 0, .002 * i)) for i in range(n)]
    kp = np.full((n, 21, 3), np.nan)
    uv = np.array([uv21(T) for T in poses])
    frames = []
    for i, T in enumerate(poses):
        kp[i] = 0
        kp[i][PALM] = apply_T(T, MODEL) + [0, 0, .02]            # RGB reads 20 mm too far
        f = {"depth": None}
        if depth:
            cv2.imwrite(str(run / f"depth/{i:06d}.png"), np.rint(plane_depth(T) * 1000).clip(0, 65535).astype(np.uint16))
            f["depth"] = f"depth/{i:06d}.png"
        frames.append(json.dumps(f))
    ok = np.ones(n, bool)
    ok[3] = False
    extra = ({f"{k}_{s}": v for s in ("right", "left") for k, v in (("kp3d_camera", kp), ("uv", uv), ("valid", ok))}
             if bimanual else {"kp3d_camera": kp, "uv": uv, "pinch_valid": ok})
    np.savez(run / "poses.npz", t=np.arange(n) / 10, **extra)
    (run / "frames.jsonl").write_text("\n".join(frames))
    Intrinsics(K, np.zeros(5), 640, 480).save(run / "intrinsics_color.json")
    for name in (("hand_model_right.json", "hand_model_left.json") if bimanual else ("hand_model.json",)):
        (run / name).write_text(json.dumps({"palm": MODEL.tolist()}))
    if depth:
        (run / "depth_info.json").write_text(json.dumps({"K": K.tolist(), "distortion_coeffs": [0.] * 5,
                                                         "depth_scale_m": .001, "T_color_depth": np.eye(4).tolist()}))
    (run / "session.json").write_text(json.dumps({"app": "bimanual" if bimanual else "mono", "T_control_camera": T_wc.tolist(),
                                                  "config": {"hand": {"side": "right"}}}))


@pytest.mark.parametrize("bimanual", [False, True])
def test_report_measures_known_offset_in_both_frames(tmp_path, bimanual):
    run = tmp_path / "s"
    make_session(run, bimanual=bimanual)
    out = sr.build(run, video=False)
    s = json.loads((out / "z_summary.json").read_text())["sides"]
    assert set(s) == ({"right", "left"} if bimanual else {"right"})
    cam, world = s["right"]["camera"], s["right"]["world"]
    assert cam["paired_frames"] == 11 and cam["depth_frames"] == 12
    assert cam["diff_mean"] == pytest.approx(20, abs=3) and world["diff_mean"] == pytest.approx(-cam["diff_mean"], abs=1e-6)
    text = (out / "report.html").read_text()
    assert "카메라 좌표 z" in text and "월드 좌표 z" in text
    rows = (out / "z_frames.csv").read_text().splitlines()
    assert len(rows) == 13 and rows[4].split(",")[2] == ""        # invalid RGB stays empty


def test_report_without_depth_still_works(tmp_path):
    run = tmp_path / "s"
    make_session(run, depth=False)
    out = sr.build(run, video=False)
    s = json.loads((out / "z_summary.json").read_text())["sides"]["right"]["camera"]
    assert s["paired_frames"] == 0 and s["rgb_frames"] == 11
    assert "depth가 저장되지 않은" in (out / "report.html").read_text()


def test_report_process_is_detached_and_failure_is_not_fatal(monkeypatch, tmp_path, capsys):
    calls = []
    monkeypatch.setattr(sr.subprocess, "Popen", lambda c, **k: calls.append((c, k)))
    sr.start_report(tmp_path)
    assert str(tmp_path) in calls[0][0] and calls[0][1].get("start_new_session", True)

    def fail(*a, **k):
        raise OSError("no")
    monkeypatch.setattr(sr.subprocess, "Popen", fail)
    sr.start_report(tmp_path)
    assert "report not started" in capsys.readouterr().out


@pytest.mark.skipif(not (ROOT / "assets/piper/piper_dual.xml").exists(), reason="PiPER assets missing")
def test_speed_limit_and_edge_hold():
    from handdata.apps.bimanual_realsense import palm_at_edge
    from handdata.apps.teleop import SimScene
    cfg = load_config(ROOT / "configs/bimanual_d415_piper.yaml")
    s = SimScene(cfg, ["right"], False, show_viewer=False)
    arm, T, previous = s.arms["right"], make_T(np.eye(3), [0, 0, .5]), None
    for k in range(30):
        T[0, 3] = .06 * max(k - 5, 0) if k < 12 else T[0, 3]        # 1.8 m/s hand × 1.5
        arm.update(k / 30, T, 1., np.eye(3), cfg.teleop)
        if previous is not None:
            assert np.linalg.norm(arm.target[0] - previous) <= cfg.teleop.max_speed / 30 + 1e-9
        previous = arm.target[0].copy()
    uv = np.full((21, 2), 200.)
    assert not palm_at_edge(uv, (848, 480))
    uv[17] = [843, 200]
    assert palm_at_edge(uv, (848, 480))
