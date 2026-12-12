from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class DetectedFace:
    bbox: np.ndarray        # x1, y1, x2, y2 (float32)
    kps: np.ndarray         # 5x2: левый глаз, правый глаз, нос, левый и правый угол рта
    det_score: float


@dataclass
class QualityReport:
    ok: bool
    metrics: dict[str, float]
    hints: list[str] = field(default_factory=list)


@dataclass
class FrameResult:
    index: int
    faces: int
    quality: QualityReport | None = None
    live_score: float | None = None
    embedding: np.ndarray | None = None
    accepted: bool = False
    reason: str | None = None
