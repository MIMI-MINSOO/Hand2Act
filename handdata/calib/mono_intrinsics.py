"""[Step 1-a] 체커보드 이미지 여러 장 → K, dist, RMS.

    python -m handdata.calib.mono_intrinsics --images "calib_raw/mono/*.png"
    python -m handdata.calib.mono_intrinsics --video calib_raw/mono_intr.mp4 --stride 15

결과: calib/mono_intrinsics.json, 코너 재투영 시각화 calib/mono_intrinsics_vis/*.png
보드를 화면 곳곳(가장자리 포함)과 여러 기울기로 15장 이상. 실제 사용과 같은 해상도·초점으로.
"""

from __future__ import annotations

import argparse
import glob

import cv2
import numpy as np

from ..config import add_config_args, load_config
from ..core.camera import Intrinsics
from ..core.imageio import imread, imwrite
from ..core.planar_board import PlanarBoard, board_pose, draw_reprojection
from ..core.video import FrameSource
from .intrinsics import calibrate


def iter_images(args):
    if args.images:
        for f in sorted(glob.glob(args.images)):
            img = imread(f)
            if img is not None:
                yield f, img
    else:
        with FrameSource(args.video, stride=args.stride) as src:
            for frame, _, idx in src:
                yield f"frame_{idx:06d}", frame


def calibrate_from_views(objs, imgs, size, fix_k3: bool = False, max_views: int = 60):
    """→ (Intrinsics, 사용한 view 인덱스, view 별 RMS). 오차가 유독 큰 view 는 한 번 제거 후 재보정."""
    idx = np.arange(len(objs))
    if len(idx) > max_views:
        idx = np.linspace(0, len(objs) - 1, max_views).astype(int)
    flags = cv2.CALIB_FIX_K3 if fix_k3 else 0

    def run(ii):
        return calibrate([objs[i] for i in ii], [imgs[i] for i in ii], size, flags)

    rms, K, dist, per = run(idx)
    bad = per > 3 * np.median(per)
    if bad.any() and (~bad).sum() >= 5:
        idx = idx[~bad]
        rms, K, dist, per = run(idx)
    intr = Intrinsics(K, np.asarray(dist).reshape(-1), size[0], size[1], float(rms),
                      {"method": "planar_board", "n_views": int(len(idx)), "per_view_rms_px": per.round(4).tolist()})
    return intr, idx, per


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.set_defaults(config="configs/mono_palm.yaml")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--images", help="이미지 glob")
    g.add_argument("--video", help="영상 파일")
    p.add_argument("--stride", type=int, default=15)
    p.add_argument("--min-views", type=int, default=8)
    p.add_argument("--fix-k3", action="store_true", help="k3=0 고정 (왜곡 작은 렌즈에서 과적합 방지)")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    cfg = load_config(a.config, a.set)
    board = PlanarBoard(cfg)
    views, objs, imgs, size = [], [], [], None
    for name, img in iter_images(a):
        s = (img.shape[1], img.shape[0])
        if size is not None and s != size:
            raise SystemExit(f"해상도가 섞여 있음: {size} vs {s} ({name})")
        size = s
        found = board.detect(img)
        print(f"{name}: {'코너 ' + str(len(found[0])) if found else '검출 실패'}")
        if found:
            views.append(img)
            objs.append(found[0])
            imgs.append(found[1])
    if len(objs) < a.min_views:
        raise SystemExit(f"보드가 검출된 이미지가 {len(objs)}장뿐 (최소 {a.min_views}장)")
    intr, used, per = calibrate_from_views(objs, imgs, size, a.fix_k3)
    intr.meta.update(board=dict(cfg.world_board), source=a.images or a.video)
    out = cfg.resolve(a.out or cfg.mono.paths.intrinsics)
    intr.save(out)
    vis = out.parent / f"{out.stem}_vis"
    for i in used:
        T, _ = board_pose(objs[i], imgs[i], intr)
        imwrite(vis / f"view_{i:03d}.png", draw_reprojection(views[i], imgs[i], objs[i], T, intr, 2 * board.square_mm))
    print(f"\nRMS {intr.rms:.3f}px, view {len(used)}/{len(objs)}장 사용 (view별 최대 {per.max():.3f}px), {size[0]}x{size[1]}")
    print(f"fx={intr.K[0, 0]:.1f} fy={intr.K[1, 1]:.1f} cx={intr.K[0, 2]:.1f} cy={intr.K[1, 2]:.1f} "
          f"dist={np.round(intr.dist, 4).tolist()}")
    print(f"저장: {out}\n시각화: {vis}")
    if intr.rms > 1.0:
        print("주의: RMS > 1px — 칸 크기·평탄도·블러 확인")


if __name__ == "__main__":
    main()
