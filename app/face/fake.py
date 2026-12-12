"""Детерминированный движок для тестов логики без нейросети.

Кодирование синтетического кадра (см. tests/synth.py):
  * пиксель (0,0) канал R  — идентификатор личности (1..250), 0 — лица нет;
  * пиксель (0,0) канал G  — оценка живости * 250;
  * пиксель (0,0) канал B  — число лиц (по умолчанию 1);
  * пиксель (0,8) канал R  — "шум" эмбеддинга (0..250): вектор смещается на
    a*u, a = шум/50, u — единичный случайный вектор; s ~ 1/sqrt(1+a^2).
Остальная площадь — текстура для фильтра качества и проверки движения.
"""

from __future__ import annotations

import numpy as np

from .types import DetectedFace


def identity_vector(identity: int) -> np.ndarray:
    rng = np.random.default_rng(10_000 + identity)
    v = rng.standard_normal(512).astype(np.float32)
    return v / np.linalg.norm(v)


class FakeFaceEngine:
    def __init__(self, model_version: str) -> None:
        self.model_version = model_version
        self.timings: dict[str, float] = {}

    def detect(self, img: np.ndarray) -> list[DetectedFace]:
        b, g, r = (int(x) for x in img[0, 0])
        if r == 0:
            return []
        n = max(1, b)
        h, w = img.shape[:2]
        cx, cy, s = w / 2, h / 2, min(w, h) * 0.4
        bbox = np.array([cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2], dtype=np.float32)
        kps = np.array(
            [
                [cx - 0.18 * s, cy - 0.12 * s],
                [cx + 0.18 * s, cy - 0.12 * s],
                [cx, cy + 0.05 * s],
                [cx - 0.14 * s, cy + 0.22 * s],
                [cx + 0.14 * s, cy + 0.22 * s],
            ],
            dtype=np.float32,
        )
        return [DetectedFace(bbox=bbox, kps=kps, det_score=0.95) for _ in range(n)]

    def embed(self, img: np.ndarray, face: DetectedFace) -> np.ndarray:
        identity = int(img[0, 0, 2])
        noise = int(img[0, 8, 2])
        v = identity_vector(identity)
        if noise:
            u = np.random.default_rng(noise).standard_normal(512).astype(np.float32)
            v = v + (noise / 50.0) * u / np.linalg.norm(u)
        return (v / np.linalg.norm(v)).astype(np.float32)

    def live_score(self, img: np.ndarray, face: DetectedFace) -> float | None:
        return float(img[0, 0, 1]) / 250.0
