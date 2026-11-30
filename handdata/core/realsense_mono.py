"""RealSense 컬러 1대: 최신 프레임만 읽기, 기기에 저장된 공장 intrinsic, IMU 중력 방향.

공장 intrinsic 은 기기(시리얼)·해상도마다 다르므로 연결된 카메라에서 직접 읽는다 (모델 공통 공식값은 없음).
"""

from __future__ import annotations

import time

import numpy as np

from .camera import Intrinsics, intrinsics_from_realsense


def list_color_cameras() -> list[dict]:
    import pyrealsense2 as rs
    out = []
    for d in rs.context().query_devices():
        def g(k):
            return d.get_info(k) if d.supports(k) else ""
        out.append({"name": g(rs.camera_info.name), "serial": g(rs.camera_info.serial_number),
                    "usb": g(rs.camera_info.usb_type_descriptor)})
    return out


def read_gravity(serial: str, samples: int = 60) -> np.ndarray | None:
    """정지 상태 가속도 → 카메라 좌표계(x 오른쪽, y 아래, z 앞)의 '아래' 단위 벡터. IMU 가 없거나 움직이면 None.

    컬러 스트림을 열기 전에 호출할 것. 가속도계 축은 컬러 카메라와 나란하다고 근사(오차 1도 안팎).
    """
    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.accel)
    try:
        pipe.start(cfg)
    except RuntimeError:
        return None
    acc = []
    try:
        t0 = time.perf_counter()
        while len(acc) < samples and time.perf_counter() - t0 < 4:
            f = pipe.wait_for_frames(1000).first_or_default(rs.stream.accel)
            if f:
                a = f.as_motion_frame().get_motion_data()
                acc.append([a.x, a.y, a.z])
    except RuntimeError:
        pass
    finally:
        pipe.stop()
    if len(acc) < 10:
        return None
    acc = np.array(acc[5:])
    m = acc.mean(0)
    if not 8.5 < np.linalg.norm(m) < 11.0 or acc.std(0).max() > 0.5:
        return None
    return -m / np.linalg.norm(m)            # 정지 시 측정값은 중력의 반대 방향


class RealSenseColor:
    """with RealSenseColor() as cam: for frame, t, idx in cam: ...   (FrameSource 와 같은 형태)"""

    def __init__(self, serial: str | None = None, width: int = 640, height: int = 480, fps: int = 30,
                 exposure_ms: float | None = None):
        cams = list_color_cameras()
        if not cams:
            raise SystemExit("RealSense 가 연결돼 있지 않음 (Viewer 가 켜져 있으면 끌 것)")
        if serial is None:
            serial = next((c["serial"] for c in cams if "435" in c["name"]), cams[0]["serial"])
        self.info = next((c for c in cams if c["serial"] == serial), None)
        if self.info is None:
            raise SystemExit(f"시리얼 {serial} 카메라가 없음. 연결됨: {cams}")
        self.serial, self.size, self.fps, self.exposure_ms = serial, (width, height), fps, exposure_ms

    def __enter__(self):
        import pyrealsense2 as rs
        self.rs, self.pipe = rs, rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.color, *self.size, rs.format.bgr8, self.fps)
        self.profile = self.pipe.start(cfg)
        for s in self.profile.get_device().query_sensors():
            if s.is_color_sensor():
                if s.supports(rs.option.auto_exposure_priority):
                    s.set_option(rs.option.auto_exposure_priority, 0)      # 어두워도 fps 를 낮추지 않음
                if self.exposure_ms is not None:
                    s.set_option(rs.option.enable_auto_exposure, 0)
                    r = s.get_option_range(rs.option.exposure)
                    s.set_option(rs.option.exposure, float(np.clip(self.exposure_ms * 10, r.min, r.max)))
        return self

    def __exit__(self, *exc):
        self.pipe.stop()

    def intrinsics(self) -> Intrinsics:
        v = self.profile.get_stream(self.rs.stream.color).as_video_stream_profile()
        return intrinsics_from_realsense(v.get_intrinsics(), serial=self.serial, fps=self.fps)

    def __iter__(self):
        t0, idx = time.perf_counter(), 0
        while True:
            try:
                fs = self.pipe.wait_for_frames(3000)
            except RuntimeError as exc:
                raise SystemExit(f"카메라 프레임이 끊김: {exc}") from exc
            while True:                                                    # 밀린 프레임은 버리고 최신만
                newer = self.pipe.poll_for_frames()
                if not newer or newer.size() == 0:
                    break
                fs = newer
            c = fs.get_color_frame()
            if c:
                yield np.asanyarray(c.get_data()).copy(), time.perf_counter() - t0, idx
                idx += 1
