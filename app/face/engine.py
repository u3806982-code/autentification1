"""Обёртка над InsightFace: детекция SCRFD, эмбеддинг ArcFace (512, L2),
пассивная оценка живости (addon liveness, вход 80x80).

Этапы вызываются раздельно, чтобы замерять время каждого (эксперимент E4)
и запускать тяжёлые этапы только для кадров, прошедших контроль качества.
"""

from __future__ import annotations

import threading
import time
from typing import Protocol

import numpy as np

from .types import DetectedFace


class FaceEngine(Protocol):
    model_version: str

    def detect(self, img: np.ndarray) -> list[DetectedFace]: ...

    def embed(self, img: np.ndarray, face: DetectedFace) -> np.ndarray: ...

    def live_score(self, img: np.ndarray, face: DetectedFace) -> float | None: ...


class _Face(dict):
    """Минимальный объект лица в формате, ожидаемом моделями InsightFace."""

    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


class InsightFaceEngine:
    def __init__(self, name: str, model_version: str, root: str, det_size: int) -> None:
        from insightface.app import FaceAnalysis

        self.model_version = model_version
        self._fa = FaceAnalysis(
            name=name,
            root=root,
            allowed_modules=["detection", "recognition"],
            addons=["liveness"],
            liveness_mode="observe",
            providers=["CPUExecutionProvider"],
        )
        self._fa.prepare(ctx_id=-1, det_size=(det_size, det_size))
        self._det = self._fa.det_model
        self._rec = self._fa.models["recognition"]
        self._live = self._fa.addons["liveness"]
        # onnxruntime InferenceSession потокобезопасен для run(), но
        # детектор InsightFace хранит состояние размера входа — сериализуем.
        self._det_lock = threading.Lock()
        self.timings: dict[str, float] = {}

    def detect(self, img: np.ndarray) -> list[DetectedFace]:
        t = time.perf_counter()
        with self._det_lock:
            bboxes, kpss = self._det.detect(img, max_num=0, metric="default")
        self.timings["detect"] = time.perf_counter() - t
        out: list[DetectedFace] = []
        for i in range(bboxes.shape[0]):
            out.append(
                DetectedFace(
                    bbox=bboxes[i, :4].astype(np.float32),
                    kps=kpss[i].astype(np.float32),
                    det_score=float(bboxes[i, 4]),
                )
            )
        return out

    def embed(self, img: np.ndarray, face: DetectedFace) -> np.ndarray:
        t = time.perf_counter()
        f = _Face(bbox=face.bbox, kps=face.kps, det_score=face.det_score)
        self._rec.get(img, f)
        self.timings["embed"] = time.perf_counter() - t
        emb = np.asarray(f["embedding"], dtype=np.float32)
        return emb / np.linalg.norm(emb)

    def live_score(self, img: np.ndarray, face: DetectedFace) -> float | None:
        t = time.perf_counter()
        res = self._live.predict(img, face.kps)
        self.timings["liveness"] = time.perf_counter() - t
        if res.get("status") != "ok":
            return None  # лицо слишком близко к краю кадра
        return float(res["live_score"])


def build_engine(kind: str, *, name: str, model_version: str, root: str, det_size: int) -> FaceEngine:
    if kind == "insightface":
        return InsightFaceEngine(name, model_version, root, det_size)
    if kind == "fake":
        from .fake import FakeFaceEngine

        return FakeFaceEngine(model_version)
    raise ValueError(f"unknown FACE_ENGINE {kind!r}")
