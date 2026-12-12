"""Конвейер распознавания для серии кадров:

кадр -> детекция -> ровно одно лицо -> качество -> живость -> эмбеддинг.

Порядок выбран так, чтобы ресурсоёмкий эмбеддинг считался только для
кадров, прошедших дешёвые проверки. Кадры не сохраняются.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from app.config import Params
from app.decision.policy import Reason
from app.decision.similarity import l2_normalize

from .engine import FaceEngine
from .liveness import StubLiveness, aggregate_liveness, series_motion
from .quality import assess
from .types import FrameResult


@dataclass
class SeriesResult:
    reason: Reason                       # OK или причина, по которой серия непригодна
    embeddings: list[np.ndarray] = field(default_factory=list)
    s_live: float = 0.0
    motion: float = 0.0
    frames: list[FrameResult] = field(default_factory=list)
    hints: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def accepted(self) -> int:
        return sum(1 for f in self.frames if f.accepted)

    def query_embedding(self) -> np.ndarray:
        return l2_normalize(np.mean(np.stack(self.embeddings), axis=0))

    def summary(self) -> dict:
        return {
            "frames": len(self.frames),
            "accepted": self.accepted,
            "motion": round(self.motion, 3),
            "per_frame": [
                {
                    "faces": f.faces,
                    "accepted": f.accepted,
                    "reason": f.reason,
                    "live": None if f.live_score is None else round(f.live_score, 4),
                    "quality": f.quality.metrics if f.quality else None,
                }
                for f in self.frames
            ],
            "timings_ms": self.timings_ms,
        }


def _acc(t: dict[str, float], key: str, dt: float) -> None:
    t[key] = round(t.get(key, 0.0) + dt * 1000.0, 2)


def process_series(
    engine: FaceEngine,
    frames: Sequence[np.ndarray],
    params: Params,
    *,
    min_accepted: int,
    min_motion: float,
    liveness_stub: StubLiveness | None = None,
    embed_max: int | None = None,
) -> SeriesResult:
    res = SeriesResult(reason=Reason.OK)
    t_total = time.perf_counter()
    live_scores: list[float | None] = []
    face_crops: list[np.ndarray] = []
    reasons_seen: list[Reason] = []
    candidates: list = []

    for i, img in enumerate(frames):
        fr = FrameResult(index=i, faces=0)
        res.frames.append(fr)
        t = time.perf_counter()
        faces = engine.detect(img)
        _acc(res.timings_ms, "detect", time.perf_counter() - t)
        fr.faces = len(faces)
        if not faces:
            fr.reason = Reason.NO_FACE.value
            reasons_seen.append(Reason.NO_FACE)
            continue
        if len(faces) > 1:
            fr.reason = Reason.MULTIPLE_FACES.value
            reasons_seen.append(Reason.MULTIPLE_FACES)
            continue
        face = faces[0]
        t = time.perf_counter()
        fr.quality = assess(img, face, params.quality)
        _acc(res.timings_ms, "quality", time.perf_counter() - t)
        if not fr.quality.ok:
            fr.reason = Reason.QUALITY_LOW.value
            reasons_seen.append(Reason.QUALITY_LOW)
            for h in fr.quality.hints:
                if h not in res.hints:
                    res.hints.append(h)
            continue
        t = time.perf_counter()
        fr.live_score = liveness_stub.value if liveness_stub else engine.live_score(img, face)
        _acc(res.timings_ms, "liveness", time.perf_counter() - t)
        fr.accepted = True
        live_scores.append(fr.live_score)
        candidates.append((face.det_score, i, img, face))
        x1, y1, x2, y2 = (int(max(0, v)) for v in face.bbox[:4])
        gray = img[y1:y2, x1:x2].mean(axis=2) if y2 > y1 and x2 > x1 else img.mean(axis=2)
        face_crops.append(np.asarray(_resize(gray), dtype=np.uint8))

    # Эмбеддинг — самый дорогой этап: считаем его только для лучших кадров.
    chosen = sorted(candidates, key=lambda c: -c[0])[: embed_max or len(candidates)]
    for _, i, img, face in sorted(chosen, key=lambda c: c[1]):
        t = time.perf_counter()
        emb = engine.embed(img, face)
        _acc(res.timings_ms, "embed", time.perf_counter() - t)
        res.frames[i].embedding = emb
        res.embeddings.append(emb)

    res.motion = series_motion(face_crops) if face_crops else 0.0
    res.s_live = aggregate_liveness(live_scores, res.motion, min_motion)
    _acc(res.timings_ms, "total", time.perf_counter() - t_total)

    if res.accepted < min_accepted:
        if Reason.MULTIPLE_FACES in reasons_seen:
            res.reason = Reason.MULTIPLE_FACES
        elif Reason.QUALITY_LOW in reasons_seen:
            res.reason = Reason.QUALITY_LOW
        else:
            res.reason = Reason.NO_FACE
        if not res.hints and res.reason == Reason.NO_FACE:
            res.hints.append("Лицо не найдено: расположите лицо в центре кадра")
        if res.reason == Reason.MULTIPLE_FACES:
            res.hints.append("В кадре должен быть только один человек")
    elif len(frames) > 1 and res.motion < min_motion:
        res.reason = Reason.STATIC_SERIES
    return res


def _resize(gray: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.resize(gray.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
