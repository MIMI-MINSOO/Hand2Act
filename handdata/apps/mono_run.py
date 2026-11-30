"""[오프라인] mp4 → 프레임별 손 pose / EE / gripper + overlay 영상 + 그래프.

    python -m handdata.apps.mono_run --video data/raw/hand.mp4 --out data/mono/run1
    python -m handdata.apps.mono_run --video data/raw/hand.mp4 --out data/mono/run1_ippe --set mono.pnp.method=ippe

출력: mono_palm.npz, meta.json, overlay.mp4, series.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from ..config import add_config_args, load_config
from ..core.geometry import inv_T
from ..core.tracker import HandTracker
from ..core.video import FrameSource
from ..mono_pipeline import MonoBuffer, MonoPalmPipeline, save_mono
from ..pipeline import FLAG_NAMES
from ..viz_mono import draw_mono, plot_series


def print_summary(arr: dict, method: str) -> None:
    v = arr["valid"]
    n = len(v)
    print(f"프레임 {n}, 유효 {v.sum()} ({100 * v.mean() if n else 0:.0f}%)  "
          + ", ".join(f"{name} {c}" for b, name in FLAG_NAMES.items() if (c := int(((arr['flags'] & b) > 0).sum()))))
    if not v.any():
        return
    rp = arr["reproj_px"][v]
    g = arr["gripper_raw"][v]
    print(f"재투영 RMS px: 중앙값 {np.median(rp):.2f}, p95 {np.percentile(rp, 95):.2f}")
    print(f"gripper 원시값({method}) p5 {np.percentile(g, 5):.2f} / p95 {np.percentile(g, 95):.2f} "
          f"← mono.gripper.{method}.closed/open 설정 참고")
    names, cnt = np.unique(arr["choice"][v], return_counts=True)
    print("해 선택:", dict(zip(names.tolist(), cnt.tolist())))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.set_defaults(config="configs/mono_palm.yaml")
    p.add_argument("--video", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--no-overlay", action="store_true")
    a = p.parse_args()

    cfg = load_config(a.config, a.set)
    pipe = MonoPalmPipeline.from_files(cfg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    buf, vw, checked = MonoBuffer(), None, False
    T_cam_world = inv_T(pipe.T_world_cam)
    with HandTracker.from_config(cfg) as tracker, \
            FrameSource(a.video, stride=a.stride, max_frames=a.max_frames) as src:
        for frame, t, _ in src:
            if not checked:
                pipe.intr.check_frame(frame)
                checked = True
            r = pipe.process(t, tracker.detect(frame, t))
            buf.add(r)
            if a.no_overlay:
                continue
            if vw is None:
                vw = cv2.VideoWriter(str(out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     max(src.fps / max(a.stride, 1), 1.0), (frame.shape[1], frame.shape[0]))
                if not vw.isOpened():
                    raise SystemExit("overlay 영상을 열 수 없음 (--no-overlay 로 건너뛰기)")
            vw.write(draw_mono(frame, pipe.intr, r, pipe.template, T_cam_world))
    if vw is not None:
        vw.release()
    if not len(buf):
        raise SystemExit("영상에서 읽은 프레임이 없음")
    arr = buf.to_arrays()
    path = save_mono(out, arr, cfg, pipe, {"video": str(a.video), "stride": a.stride})
    png = plot_series(arr, out / "series.png", pipe.pnp.max_reproj_px, f"{Path(a.video).name} ({cfg.mono.pnp.method})")
    print_summary(arr, cfg.mono.gripper.method)
    print(f"저장: {path}\n      {png}" + ("" if a.no_overlay else f"\n      {out / 'overlay.mp4'}"))


if __name__ == "__main__":
    main()
