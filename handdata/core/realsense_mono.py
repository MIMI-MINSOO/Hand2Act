"""One serial-bound RealSense color stream; no IMU or camera-index fallback.

Depth is optional and evaluation-only: raw unaligned Z16 saved next to RGB. It is
never passed to hand tracking, PnP or teleoperation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
import sys
import json
from pathlib import Path

import numpy as np

from .camera import Intrinsics, intrinsics_from_realsense


@dataclass
class CameraFrame:
    serial: str
    image_bgr: np.ndarray
    frame_number: int
    sensor_timestamp_ms: float
    timestamp_domain: str
    host_received_ns: int
    metadata: dict = field(default_factory=dict)


@dataclass
class ColorDepthFrame(CameraFrame):
    depth_raw: np.ndarray | None = None      # uint16, depth sensor pixels (not aligned)
    depth_meta: dict | None = None


class RealSenseColor:
    def __init__(self, serial, width=640, height=480, fps=30, timeout_ms=2000,
                 startup_timeout_ms=10000, record_depth=False):
        if not str(serial).strip():
            raise ValueError("a RealSense serial number is required")
        self.serial = str(serial)
        self.width, self.height, self.fps = int(width), int(height), int(fps)
        self.timeout_ms = int(timeout_ms)
        self.startup_timeout_ms = int(startup_timeout_ms)
        self.record_depth, self.depth_info = bool(record_depth), None
        self.received_first_frame = False
        if min(self.width, self.height, self.fps, self.timeout_ms, self.startup_timeout_ms) <= 0:
            raise ValueError("stream dimensions, FPS and timeout must be positive")
        self.pipeline = self.intrinsics = None
        self.device_info = {}
        self.sdk_info = {}

    def __enter__(self):
        import pyrealsense2 as rs
        self.rs = rs
        native = sys.modules.get("pyrealsense2.pyrealsense2", rs)
        self.sdk_info = {"module": getattr(native, "__file__", None),
                         "version": getattr(native, "__version__", None)}
        pipeline, config = rs.pipeline(), rs.config()
        config.enable_device(self.serial)
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        if self.record_depth:
            config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        try:
            profile = pipeline.start(config)
            self.pipeline = pipeline
            video = profile.get_stream(rs.stream.color).as_video_stream_profile()
            if (video.width(), video.height(), video.fps()) != (self.width, self.height, self.fps):
                raise ValueError("active color profile differs from the requested profile")
            self.intrinsics = intrinsics_from_realsense(
                video.get_intrinsics(), serial=self.serial, fps=self.fps)
            device = profile.get_device()
            for name in ("name", "serial_number", "firmware_version", "usb_type_descriptor"):
                key = getattr(rs.camera_info, name)
                self.device_info[name] = device.get_info(key) if device.supports(key) else None
            if self.device_info["serial_number"] != self.serial:
                raise ValueError("active RealSense serial differs from the requested serial")
            if self.record_depth:
                depth = profile.get_stream(rs.stream.depth).as_video_stream_profile()
                d, e = depth.get_intrinsics(), depth.get_extrinsics_to(video)
                # librealsense stores rotation column-major: p_color = R p_depth + t [m].
                R = np.asarray(e.rotation, float).reshape(3, 3, order="F")
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = R, np.asarray(e.translation, float)
                self.depth_info = {
                    "use": "evaluation reference only; never used by hand tracking or teleop",
                    "serial": self.serial, "width": int(d.width), "height": int(d.height), "fps": int(depth.fps()),
                    "K": [[d.fx, 0., d.ppx], [0., d.fy, d.ppy], [0., 0., 1.]],
                    "distortion_model": str(d.model), "distortion_coeffs": [float(x) for x in d.coeffs],
                    "depth_scale_m": float(device.first_depth_sensor().get_depth_scale()),
                    "T_color_depth": T.tolist(), "alignment": "raw depth pixels, not aligned to color",
                    "invalid_value": 0}
        except Exception:
            self.close()
            raise
        return self

    def read(self):
        if self.pipeline is None:
            raise RuntimeError("color stream is not started")
        timeout = self.timeout_ms if self.received_first_frame else self.startup_timeout_ms
        frames = self.pipeline.wait_for_frames(timeout)
        color = frames.get_color_frame()
        received = time.monotonic_ns()
        if not color:
            raise RuntimeError("RealSense returned no color frame")
        self.received_first_frame = True
        metadata = {}
        for name in ("frame_timestamp", "sensor_timestamp", "actual_exposure",
                     "backend_timestamp", "time_of_arrival"):
            key = getattr(self.rs.frame_metadata_value, name, None)
            if key is not None and color.supports_frame_metadata(key):
                metadata[name] = int(color.get_frame_metadata(key))
        image = np.asanyarray(color.get_data()).copy()
        self.intrinsics.check_frame(image)
        fields = (self.serial, image, int(color.get_frame_number()), float(color.get_timestamp()),
                  str(color.get_frame_timestamp_domain()), received, metadata)
        if not self.record_depth:
            return CameraFrame(*fields)
        depth = frames.get_depth_frame()
        if not depth:
            return ColorDepthFrame(*fields)
        return ColorDepthFrame(*fields, np.asanyarray(depth.get_data()).copy(),
                               {"depth_frame_number": int(depth.get_frame_number()),
                                "depth_sensor_timestamp_ms": float(depth.get_timestamp()),
                                "depth_timestamp_domain": str(depth.get_frame_timestamp_domain())})

    def close(self):
        if self.pipeline is not None:
            pipeline, self.pipeline = self.pipeline, None
            pipeline.stop()

    def __exit__(self, *exc):
        self.close()


class RecordedColor:
    """Replay saved RGB with original sensor/host timestamps; never opens hardware."""

    def __init__(self, root):
        self.root = Path(root).resolve()

    def __enter__(self):
        session = json.loads((self.root / "session.json").read_text(encoding="utf-8"))
        self.intrinsics = Intrinsics.load(self.root / "intrinsics_color.json")
        self.serial = str(session["serial"])
        if self.intrinsics.meta.get("serial") != self.serial:
            raise ValueError("recorded factory intrinsic serial does not match the session")
        self.device_info, self.sdk_info = session.get("device", {}), session.get("sdk", {})
        self.frames = iter(json.loads(line) for line in
                           (self.root / "frames.jsonl").read_text(encoding="utf-8").splitlines())
        return self

    def read(self):
        import cv2
        row = next(self.frames)
        if "image" not in row:
            raise ValueError("RGB replay requires an input captured with --record")
        path = (self.root / row["image"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("recorded image path escapes the session directory")
        image = cv2.imread(str(path))
        if image is None:
            raise OSError(f"could not decode recorded RGB: {path}")
        self.intrinsics.check_frame(image)
        return CameraFrame(self.serial, image, int(row["frame_number"]),
                           float(row["sensor_timestamp_ms"]), str(row["timestamp_domain"]),
                           int(row["host_received_ns"]), row.get("metadata", {}))

    def __exit__(self, *exc):
        pass
