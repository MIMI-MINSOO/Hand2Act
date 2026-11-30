"""mono Step 1·2: 렌더링한 체커보드로 intrinsic / extrinsic / 손바닥 템플릿 검증."""

import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from handdata.calib.mono_extrinsics import load_extrinsics
from handdata.calib.mono_intrinsics import calibrate_from_views
from handdata.config import load_config
from handdata.core.camera import Intrinsics
from handdata.core.geometry import apply_T, inv_T, make_T, palm_frame, rot_angle
from handdata.core.imageio import imread, imwrite
from handdata.core.landmarks import PALM
from handdata.core.palm_template import make_template
from handdata.core.planar_board import PlanarBoard, board_pose, canonical_order

from .synthetic import _RIGHT_HAND, camera

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs/mono_palm.yaml")
COLS, ROWS, SQ = CFG.world_board.cols, CFG.world_board.rows, CFG.world_board.square_mm
INTR = camera(1280, 720, 900.0)
DIST = [0.1, -0.2, 0.001, -0.0008, 0.05]


def render(T_cam_world, intr=INTR, px=6):
    """내부코너 (0,0) 이 월드 원점이 되도록 체커보드를 렌더링 (왜곡 없음)."""
    m = 1                                                            # 흰 여백 (칸)
    h, w = int((ROWS + 1 + 2 * m) * SQ * px), int((COLS + 1 + 2 * m) * SQ * px)
    board = np.full((h, w), 255, np.uint8)
    s = int(SQ * px)
    for i in range(ROWS + 1):
        for j in range(COLS + 1):
            if (i + j) % 2 == 0:
                board[(i + m) * s:(i + m + 1) * s, (j + m) * s:(j + m + 1) * s] = 20
    # 보드 픽셀 (u,v) → 월드 mm. warpPerspective 는 픽셀 중심이 정수라 0.5px 보정
    A = np.array([[1 / px, 0, -(m + 1) * SQ + 0.5 / px], [0, 1 / px, -(m + 1) * SQ + 0.5 / px], [0, 0, 1.0]])
    H = intr.K @ np.c_[T_cam_world[:3, 0], T_cam_world[:3, 1], T_cam_world[:3, 3]] @ A
    big = cv2.GaussianBlur(board, (0, 0), 2.0)
    out = cv2.warpPerspective(big, H, (intr.width, intr.height), flags=cv2.INTER_AREA, borderValue=200)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def view(rng, tilt=25):
    R = Rotation.from_euler("xyz", [rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), rng.uniform(-15, 15)],
                            degrees=True).as_matrix()
    c = np.array([(COLS - 1) * SQ / 2, (ROWS - 1) * SQ / 2, 0])
    return make_T(R, np.array([rng.uniform(-60, 60), rng.uniform(-30, 30), rng.uniform(420, 560)]) - R @ c)


def test_extrinsic_from_rendered_board():
    board, rng = PlanarBoard(CFG), np.random.default_rng(0)
    for _ in range(6):
        T = view(rng)
        found = board.detect(render(T))
        assert found is not None, "체커보드 검출 실패"
        Te, err = board_pose(*found, INTR)
        assert np.linalg.norm(Te[:3, 3] - T[:3, 3]) < 1.5 and np.degrees(rot_angle(Te[:3, :3], T[:3, :3])) < 0.3
        assert np.sqrt(np.mean(err ** 2)) < 0.3


def test_corner_order_is_canonical():
    T = view(np.random.default_rng(1))
    uv = INTR.project(apply_T(T, PlanarBoard(CFG).object_points()))
    g = uv.reshape(ROWS, COLS, 2)
    for variant in (g, g[::-1, ::-1], g[:, ::-1], g[::-1]):          # 180도, 좌우·상하 뒤집힌 순서
        assert np.allclose(canonical_order(variant, COLS, ROWS), uv)


def test_intrinsics_recovered_with_distortion():
    intr = camera(1280, 720, 900.0, dist=DIST)
    board, rng, objs, imgs = PlanarBoard(CFG), np.random.default_rng(2), [], []
    for _ in range(20):
        obj = board.object_points()
        objs.append(obj)
        imgs.append(intr.project(apply_T(view(rng, 35), obj)) + rng.normal(0, 0.15, (len(obj), 2)))
    est, used, _ = calibrate_from_views(objs, imgs, (1280, 720))
    assert est.rms < 0.4 and abs(est.K[0, 0] - 900) / 900 < 0.01 and len(used) >= 15


def flat_hand(side, R2=20.0, xy=(260.0, 20.0)):
    """책상(z=0) 위에 편 손 21점 [월드 mm]. 오른손 손등이 카메라 쪽(손바닥이 책상 = +z)."""
    P = _RIGHT_HAND * np.array([1, 1, 0]) * 1000
    if side == "left":
        P = P * np.array([1, -1, 1])
    return P @ Rotation.from_euler("z", R2, degrees=True).as_matrix().T + [*xy, 0]


@pytest.mark.parametrize("side", ["right", "left"])
def test_template_from_homography(side):
    intr = camera(1280, 720, 900.0, dist=DIST)
    board = PlanarBoard(CFG)
    T = make_T(Rotation.from_euler("xy", [28, -12], degrees=True).as_matrix(), [-150, -60, 620])
    obj = board.object_points()
    hand = flat_hand(side)
    tpl = make_template(intr.project(apply_T(T, hand)), obj, intr.project(apply_T(T, obj)), intr, side)
    o, R = palm_frame(hand[PALM], side)
    assert np.allclose(tpl.points, (hand[PALM] - o) @ R, atol=0.05)
    assert R[2, 2] > 0.99                                            # 손바닥 법선 = 책상 쪽(+z)
    assert np.allclose(tpl.points[0], 0, atol=1e-9) and abs(tpl.points[2, 1]) < 1e-6
    assert tpl.meta["wrist_middle_mm"] == pytest.approx(92.0, abs=0.1)


def test_template_height_parallax_and_correction():
    """관절이 책상에서 10mm 떠 있으면 순수 homography 템플릿이 커지고, plane_offset_mm 로 보정됨."""
    board, obj = PlanarBoard(CFG), PlanarBoard(CFG).object_points()
    T = make_T(Rotation.from_euler("x", 25, degrees=True).as_matrix(), [-150, -40, 600])
    hand = flat_hand("right") + [0, 0, -10.0]                         # 월드 +z 가 책상 속 → 위로 뜨면 -z
    uv, buv = INTR.project(apply_T(T, hand)), INTR.project(apply_T(T, obj))
    raw = make_template(uv, obj, buv, INTR, "right").meta["wrist_middle_mm"]
    fix = make_template(uv, obj, buv, INTR, "right", 10.0).meta["wrist_middle_mm"]
    print(f"\n  템플릿 wrist–middle: 실제 92.0 / homography {raw:.2f} / 보정 {fix:.2f} mm (카메라 거리 {np.linalg.norm(inv_T(T)[:3, 3]):.0f})")
    assert raw > 93.0 and fix == pytest.approx(92.0, abs=0.1)
    assert board.square_mm == SQ


def test_imageio_non_ascii_path(tmp_path):
    img = np.random.default_rng(0).integers(0, 255, (20, 30, 3), np.uint8)
    p = imwrite(tmp_path / "한글 폴더" / "사진.png", img)
    assert np.array_equal(imread(p), img) and imread(tmp_path / "없음.png") is None


def test_calibration_cli_end_to_end(tmp_path):
    """렌더링 이미지(한글 경로) → intrinsics CLI → extrinsics CLI."""
    rng = np.random.default_rng(5)
    for k in range(14):
        imwrite(tmp_path / "사진" / f"v{k:02d}.png", render(view(rng, 32)))
    Tw = view(rng, 15)
    imwrite(tmp_path / "사진" / "world.jpg", render(Tw))
    out = tmp_path / "calib"
    common = ["--config", str(ROOT / "configs/mono_palm.yaml"), "--set",
              f"mono.paths.intrinsics={(out / 'K.json').as_posix()}", f"mono.paths.extrinsics={(out / 'E.json').as_posix()}"]

    def run(*args):
        r = subprocess.run([sys.executable, "-m", *args, *common], cwd=ROOT, capture_output=True, encoding="utf-8",
                           env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout

    run("handdata.calib.mono_intrinsics", "--images", str(tmp_path / "사진" / "v*.png"))
    intr = Intrinsics.load(out / "K.json")
    assert abs(intr.K[0, 0] - 900) / 900 < 0.02 and len(list((out / "K_vis").glob("*.png"))) >= 8
    run("handdata.calib.mono_extrinsics", "--image", str(tmp_path / "사진" / "world.jpg"))
    T = load_extrinsics(out / "E.json")
    assert np.linalg.norm(T[:3, 3] - Tw[:3, 3]) < 12 and (out / "E_vis.png").exists()
