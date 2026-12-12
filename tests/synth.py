"""Синтетические кадры для FakeFaceEngine (см. app/face/fake.py)."""

from __future__ import annotations

import numpy as np



def make_frame(identity: int, live: float = 0.9, faces: int = 1, noise: int = 0,
               seed: int = 0, size: int = 320, brightness: int = 130) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), brightness, dtype=np.int16)
    img += rng.integers(-40, 40, size=img.shape, dtype=np.int16)  # текстура: резкость и движение
    img = np.clip(img, 0, 255).astype(np.uint8)
    img[0:8, 0:8] = (faces, int(round(live * 250)), identity)
    img[0:8, 8:16] = (0, 0, noise)
    return img


def series_b64(identity: int, n: int, live: float = 0.9, faces: int = 1, noise: int = 0,
               static: bool = False, brightness: int = 130) -> list[str]:
    # PNG, а не JPEG: служебные пиксели должны пережить сжатие без потерь.
    import base64
    import cv2

    out = []
    for i in range(n):
        img = make_frame(identity, live, faces, noise, seed=0 if static else i, brightness=brightness)
        ok, buf = cv2.imencode(".png", img)
        assert ok
        out.append(base64.b64encode(buf.tobytes()).decode())
    return out
