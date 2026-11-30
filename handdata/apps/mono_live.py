"""[실시간] 웹캠 → 손 pose overlay + 기록.

    python -m handdata.apps.mono_live --camera 0

키: r 기록 시작/정지 · c 상태 리셋(필터·이전 pose·relative 기준) · m 미러 · q 종료
카메라 해상도는 intrinsics 파일과 같은 값으로 엶. 다르면 에러.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from ..config import add_config_args, load_config
from ..core.geometry import inv_T
from ..core.tracker import HandTracker
from ..core.video import FrameSource
from ..mono_pipeline import MonoBuffer, MonoPalmPipeline, save_mono
from ..viz_mono import draw_mono, plot_series
from .mono_run import print_summary


def _save(buf: MonoBuffer, root, cfg, pipe, camera):
    out = Path(root) / time.strftime("mono_%Y%m%d_%H%M%S")
    arr = buf.to_arrays()
    arr["t"] = arr["t"] - arr["t"][0]
    save_mono(out, arr, cfg, pipe, {"camera": camera, "live": True})
    plot_series(arr, out / "series.png", pipe.pnp.max_reproj_px, "live")
    print_summary(arr, cfg.mono.gripper.method)
    print(f"저장: {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.set_defaults(config="configs/mono_palm.yaml")
    p.add_argument("--camera", default="0", help="카메라 인덱스 (또는 스트림 URL / 영상 파일)")
    p.add_argument("--out", default="data/mono")
    p.add_argument("--no-window", action="store_true")
    a = p.parse_args()

    cfg = load_config(a.config, a.set)
    pipe = MonoPalmPipeline.from_files(cfg)
    T_cam_world = inv_T(pipe.T_world_cam)
    buf, mirror, checked, times = None, False, False, []
    with HandTracker.from_config(cfg) as tracker, \
            FrameSource(a.camera, width=pipe.intr.width, height=pipe.intr.height) as src:
        for frame, t, _ in src:
            if not checked:
                pipe.intr.check_frame(frame)
                checked = True
            tic = time.perf_counter()
            r = pipe.process(t, tracker.detect(frame, t))
            times.append(time.perf_counter() - tic)
            if buf is not None:
                buf.add(r)
            if a.no_window:
                continue
            vis = draw_mono(frame, pipe.intr, r, pipe.template, T_cam_world)
            hud = f"{np.median(times[-30:]) * 1000:.0f} ms" + (f"  REC {len(buf)}" if buf is not None else "")
            cv2.putText(vis, hud + "   r rec  c reset  m mirror  q quit", (12, vis.shape[0] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow("mono palm pnp", cv2.flip(vis, 1) if mirror else vis)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")):
                break
            if k == ord("c"):
                pipe.reset()
            if k == ord("m"):
                mirror = not mirror
            if k == ord("r"):
                if buf is None:
                    buf = MonoBuffer()
                    print("기록 시작")
                else:
                    if len(buf):
                        _save(buf, a.out, cfg, pipe, a.camera)
                    buf = None
    if buf is not None and len(buf):
        _save(buf, a.out, cfg, pipe, a.camera)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
