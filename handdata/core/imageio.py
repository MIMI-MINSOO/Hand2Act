"""한글 등 비ASCII 경로에서도 되는 이미지 입출력.

Windows 의 cv2.imread / imwrite 는 비ASCII 경로에서 실패함 (VideoCapture / VideoWriter 는 괜찮음).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def imread(path) -> np.ndarray | None:
    p = Path(path)
    if not p.is_file():
        return None
    data = np.fromfile(p, np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite(path, img: np.ndarray) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(p.suffix or ".png", img)
    if not ok:
        raise IOError(f"이미지 인코딩 실패: {p}")
    buf.tofile(p)
    return p
