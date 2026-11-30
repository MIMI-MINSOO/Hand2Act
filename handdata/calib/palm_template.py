"""[Step 2] 체커보드 옆 같은 평면에 손을 쫙 펴서 댄 이미지 1장 → hand_template.json.

    python -m handdata.calib.palm_template --image calib_raw/hand_flat.png
    python -m handdata.calib.palm_template --camera 0             # space 촬영

결과의 wrist–middle(0→9) 길이를 자로 재서 비교할 것. 관절 중심은 책상에서 약 10mm 떠 있어 실제보다 약간 크게 나옴
→ --plane-offset-mm 10 으로 보정 가능 (기본 0 = 순수 homography).
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from ..config import add_config_args, load_config
from ..core.camera import Intrinsics
from ..core.imageio import imread, imwrite
from ..core.landmarks import PALM
from ..core.palm_template import make_template
from ..core.planar_board import PlanarBoard
from ..core.tracker import HandTracker
from .mono_extrinsics import grab_image


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.set_defaults(config="configs/mono_palm.yaml")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--image")
    g.add_argument("--camera")
    p.add_argument("--plane-offset-mm", type=float, default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    cfg = load_config(a.config, a.set)
    intr = Intrinsics.load(cfg.resolve(cfg.mono.paths.intrinsics))
    img = imread(a.image) if a.image else grab_image(a.camera, intr.width, intr.height, "palm template")
    if img is None:
        raise SystemExit(f"이미지를 읽을 수 없음: {a.image}")
    intr.check_frame(img)
    found = PlanarBoard(cfg).detect(img)
    if found is None:
        raise SystemExit("보드를 찾지 못함 (손이 보드를 가리지 않게 옆에 놓을 것)")
    det = None
    with HandTracker.from_config(cfg) as tracker:
        for k in range(5):                         # VIDEO 모드: 같은 이미지를 몇 번 넣어 추적을 안정화
            det = tracker.detect(img, k / 30.0) or det
    if det is None:
        raise SystemExit("손을 찾지 못함")
    if not det.side_matched:
        print(f"주의: MediaPipe 는 {det.side} 손으로 판단, 설정은 {cfg.hand.side} (hand.side 확인)")
    off = cfg.mono.template.plane_offset_mm if a.plane_offset_mm is None else a.plane_offset_mm
    tpl = make_template(det.uv, *found, intr, cfg.hand.side, off)
    tpl.meta.update(source=a.image or f"camera {a.camera}", board=dict(cfg.world_board))
    out = cfg.resolve(a.out or cfg.mono.paths.template)
    tpl.save(out)
    vis = img.copy()
    for i, uv in enumerate(np.round(det.uv)):
        cv2.circle(vis, (int(uv[0]), int(uv[1])), 5, (0, 0, 255) if i in PALM else (255, 255, 0), -1)
    for c in np.round(found[1]):
        cv2.circle(vis, (int(c[0]), int(c[1])), 4, (0, 255, 0), 1)
    vp = imwrite(out.with_name(out.stem + "_vis.png"), vis)
    for i, q in zip(PALM, tpl.points):
        print(f"  p{i:<2d} ({q[0]:7.2f}, {q[1]:7.2f}, {q[2]:5.2f}) mm")
    print(f"wrist–middle(0→9) {tpl.meta['wrist_middle_mm']:.1f} mm, "
          f"손바닥 폭(5↔17) {tpl.meta['palm_width_mm']:.1f} mm  ← 자로 재서 비교")
    print(f"저장: {out}\n시각화: {vp}")


if __name__ == "__main__":
    main()
