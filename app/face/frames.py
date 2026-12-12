"""Декодирование кадров из браузера. Кадры живут только в памяти запроса."""

from __future__ import annotations

import base64
import binascii

import cv2
import numpy as np

MAX_SIDE = 1920


class FrameDecodeError(ValueError):
    pass


def decode_frame(data_b64: str, max_bytes: int) -> np.ndarray:
    if "," in data_b64 and data_b64.lstrip().startswith("data:"):
        data_b64 = data_b64.split(",", 1)[1]
    if len(data_b64) > (max_bytes * 4) // 3 + 4:
        raise FrameDecodeError("frame too large")
    try:
        raw = base64.b64decode(data_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise FrameDecodeError("invalid base64") from exc
    if len(raw) > max_bytes:
        raise FrameDecodeError("frame too large")
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        raise FrameDecodeError("not a decodable color image")
    h, w = img.shape[:2]
    if h < 64 or w < 64 or max(h, w) > MAX_SIDE:
        raise FrameDecodeError(f"unsupported frame size {w}x{h}")
    return img


def encode_frame_jpeg(img: np.ndarray, quality: int = 90) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return base64.b64encode(buf.tobytes()).decode()
