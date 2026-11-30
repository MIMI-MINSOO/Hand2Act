"""Preview transport must not block recording or lose control keys."""

from queue import Queue
from types import SimpleNamespace

import numpy as np
import pytest

from handdata.apps.camera_preview import CameraPreview


def transport(alive=True):
    preview = CameraPreview.__new__(CameraPreview)
    preview.frames = Queue(maxsize=1)
    preview.messages = Queue()
    preview.process = SimpleNamespace(is_alive=lambda: alive)
    return preview


def test_busy_preview_drops_only_display_frame_and_keeps_keys():
    preview = transport()
    frame = np.zeros((2, 2, 3), np.uint8)
    assert preview.show(frame) == []
    preview.messages.put(("key", 32))
    assert preview.show(frame + 1) == [32]
    assert preview.frames.qsize() == 1
    assert np.array_equal(preview.frames.get_nowait(), frame)


def test_preview_failure_is_explicit_but_user_quit_is_graceful():
    preview = transport(alive=False)
    preview.messages.put(("key", ord("q")))
    assert preview.show(None) == [ord("q")]
    with pytest.raises(RuntimeError, match="preview exited"):
        preview.show(None)
    preview.messages.put(("error", "GUI failure"))
    with pytest.raises(RuntimeError, match="GUI failure"):
        preview.show(None)


def test_korean_ime_keys_do_not_become_digits():
    from handdata.apps.camera_preview import normalize_key
    assert (0x3131 & 0xFF) == ord("1")                        # 기존 오동작 원인
    assert normalize_key(0x3131) == ord("r") and normalize_key(0x3142) == ord("q")
    assert normalize_key(0x3134) == -1 and normalize_key(-1) == -1
    assert [normalize_key(ord(c)) for c in "rR1 "] == [ord(c) for c in "rR1 "]
