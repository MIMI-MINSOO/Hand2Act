"""OpenCV preview in a spawned process so mjpython can own its GUI thread."""

from __future__ import annotations

import multiprocessing as mp
from queue import Empty, Full


# Korean IME jamo on the same physical keys. cv2.waitKey() keeps only the low byte,
# which would turn U+3131 into "1", so read waitKeyEx() and normalize here.
_JAMO = {0x3131: "r", 0x3132: "r", 0x1100: "r", 0x3142: "q", 0x3143: "q", 0x1107: "q",
         0x315B: "y", 0x116D: "y",                         # ㅛ = y (양손: yaw/full 전환)
         0x3137: "e", 0x3138: "e", 0x1103: "e"}            # ㄷ/ㄸ = e (로봇 비상정지)


def normalize_key(code):
    """waitKeyEx code -> ASCII code, or -1 for no key / an unmapped Hangul key."""
    if code < 0:
        return -1
    if code in _JAMO:
        return ord(_JAMO[code])
    if 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F or 0xAC00 <= code <= 0xD7A3:
        return -1
    return code & 0xFF


def _preview_worker(frames, messages, stop):
    import cv2

    title = "Hand2Act D415 monocular RGB"
    try:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        messages.put(("ready", None))
        displayed = False
        while not stop.is_set():
            try:
                frame = frames.get(timeout=.02)
            except Empty:
                frame = None
            if frame is not None:
                cv2.imshow(title, frame)
                displayed = True
            key = normalize_key(cv2.waitKeyEx(1))
            if key >= 0:
                messages.put(("key", key))
            if key in (27, ord("q"), ord("Q")):
                break
            if displayed and cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                messages.put(("key", ord("q")))
                break
    except Exception as exc:
        messages.put(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        cv2.destroyAllWindows()


class CameraPreview:
    """One queued frame at most; slow display never blocks camera processing."""

    def __init__(self):
        ctx = mp.get_context("spawn")  # macOS GUI libraries must not be forked.
        self.frames, self.messages, self.stop = ctx.Queue(maxsize=1), ctx.Queue(), ctx.Event()
        self.process = ctx.Process(target=_preview_worker,
                                   args=(self.frames, self.messages, self.stop), daemon=True)

    def __enter__(self):
        try:
            self.process.start()
            kind, value = self.messages.get(timeout=10.)
            if kind != "ready":
                raise RuntimeError(f"camera preview failed: {value}")
        except Empty as exc:
            self.close()
            raise RuntimeError("camera preview startup timed out; try --no-camera-preview") from exc
        except BaseException:
            self.close()
            raise
        return self

    def show(self, frame):
        keys = []
        while True:
            try:
                kind, value = self.messages.get_nowait()
            except Empty:
                break
            if kind == "error":
                raise RuntimeError(f"camera preview failed: {value}; try --no-camera-preview")
            if kind == "key":
                keys.append(value)
        if not self.process.is_alive() and not any(k in (27, ord("q"), ord("Q")) for k in keys):
            raise RuntimeError("camera preview exited; try --no-camera-preview")
        try:
            self.frames.put_nowait(frame)
        except Full:
            pass  # Drop display frames, never input observations or pose records.
        return keys

    def close(self):
        self.stop.set()
        if self.process.pid is not None:
            self.process.join(timeout=2.)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=2.)
        for queue in (self.frames, self.messages):
            queue.cancel_join_thread()
            queue.close()

    def __exit__(self, *_):
        self.close()
