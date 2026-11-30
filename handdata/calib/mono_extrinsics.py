"""[Step 1-b] 책상 위 체커보드 1장 → T_cam_world (월드 = 체커보드, 단위 mm).

    python -m handdata.calib.mono_extrinsics --image calib_raw/mono_world.png
    python -m handdata.calib.mono_extrinsics --camera 0           # space 촬영, q 취소

결과: calib/mono_extrinsics.json, calib/mono_extrinsics_vis.png. 이후 카메라나 보드를 움직이면 다시 해야 함.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..config import add_config_args, load_config
from ..core.camera import Intrinsics
from ..core.geometry import inv_T
from ..core.imageio import imread, imwrite
from ..core.planar_board import PlanarBoard, board_pose, draw_reprojection
from ..core.video import FrameSource


def save_extrinsics(path, T_cam_world, err, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encoding="utf-8", data=json.dumps({
        "T_cam_world": np.asarray(T_cam_world).tolist(), "units": "mm",
        "convention": "p_cam = T_cam_world @ p_world; world = board, +z away from camera",
        "reproj_rms_px": float(np.sqrt(np.mean(err ** 2))), "reproj_max_px": float(err.max()), **meta,
    }, indent=2, ensure_ascii=False))


def load_extrinsics(path) -> np.ndarray:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("units") != "mm":
        raise ValueError(f"extrinsics 단위가 mm 가 아님: {path}")
    return np.array(d["T_cam_world"], float)


def grab_image(camera: str, width: int, height: int, title: str) -> np.ndarray:
    with FrameSource(camera, width=width, height=height) as src:
        for frame, _, _ in src:
            vis = frame.copy()
            cv2.putText(vis, "space: capture  q: cancel", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow(title, vis)
            k = cv2.waitKey(1) & 0xFF
            if k == 32:
                cv2.destroyWindow(title)
                return frame.copy()
            if k in (27, ord("q")):
                break
    raise SystemExit("촬영 취소")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.set_defaults(config="configs/mono_palm.yaml")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--image")
    g.add_argument("--camera")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    cfg = load_config(a.config, a.set)
    intr = Intrinsics.load(cfg.resolve(cfg.mono.paths.intrinsics))
    img = imread(a.image) if a.image else grab_image(a.camera, intr.width, intr.height, "extrinsics")
    if img is None:
        raise SystemExit(f"이미지를 읽을 수 없음: {a.image}")
    intr.check_frame(img)
    board = PlanarBoard(cfg)
    found = board.detect(img)
    if found is None:
        raise SystemExit("보드를 찾지 못함: 전체가 보이는지, cols/rows 설정이 맞는지 확인")
    T, err = board_pose(*found, intr)
    out = cfg.resolve(a.out or cfg.mono.paths.extrinsics)
    save_extrinsics(out, T, err, {"board": dict(cfg.world_board), "source": a.image or f"camera {a.camera}"})
    vis = imwrite(out.with_name(out.stem + "_vis.png"),
                  draw_reprojection(img, found[1], found[0], T, intr, 2 * board.square_mm))
    cam = inv_T(T)[:3, 3]
    print(f"재투영 RMS {np.sqrt(np.mean(err ** 2)):.3f}px (최대 {err.max():.3f})")
    print(f"카메라 위치(월드) x={cam[0]:.0f} y={cam[1]:.0f} z={cam[2]:.0f} mm (z<0 = 책상 위), "
          f"거리 {np.linalg.norm(cam):.0f} mm")
    print(f"저장: {out}\n시각화: {vis}")


if __name__ == "__main__":
    main()
