"""Фильтр качества кадра. Отказ по качеству учитывается отдельно как FTA
(failure to acquire) и не смешивается с ложными отказами FRR."""

from __future__ import annotations

import cv2
import numpy as np

from app.config import QualityParams

from .types import DetectedFace, QualityReport


def head_pose_ratios(kps: np.ndarray) -> tuple[float, float]:
    """Оценка поворота головы по 5 точкам без 3D-модели.

    yaw   = (x_нос - x_середины_глаз) / межглазное расстояние; 0 — анфас.
    pitch = (y_нос - y_глаз) / (y_рта - y_глаз); ~0.5 — анфас.
    """
    le, re, nose, lm, rm = (np.asarray(p, dtype=np.float64) for p in kps)
    eye_mid = (le + re) / 2.0
    mouth_mid = (lm + rm) / 2.0
    eye_dist = float(np.linalg.norm(re - le))
    if eye_dist < 1e-6:
        return 1.0, 0.0
    yaw = float((nose[0] - eye_mid[0]) / eye_dist)
    denom = float(mouth_mid[1] - eye_mid[1])
    pitch = float((nose[1] - eye_mid[1]) / denom) if abs(denom) > 1e-6 else 0.0
    return yaw, pitch


def _face_crop(img: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in bbox[:4])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return np.zeros((112, 112), dtype=np.uint8)
    gray = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA)


def assess(img: np.ndarray, face: DetectedFace, p: QualityParams) -> QualityReport:
    crop = _face_crop(img, face.bbox)
    x1, y1, x2, y2 = face.bbox[:4]
    size = float(min(x2 - x1, y2 - y1))
    sharp = float(cv2.Laplacian(crop, cv2.CV_64F).var())
    bright = float(crop.mean())
    yaw, pitch = head_pose_ratios(face.kps)
    metrics = {
        "det_score": round(float(face.det_score), 4),
        "face_size_px": round(size, 1),
        "sharpness": round(sharp, 1),
        "brightness": round(bright, 1),
        "yaw": round(yaw, 3),
        "pitch": round(pitch, 3),
    }
    hints: list[str] = []
    if face.det_score < p.det_score_min:
        hints.append("Лицо плохо различимо: посмотрите прямо в камеру")
    if size < p.face_size_min_px:
        hints.append("Подойдите ближе к камере")
    if sharp < p.sharpness_min:
        hints.append("Изображение размыто: не двигайтесь, протрите камеру")
    if bright < p.brightness_min:
        hints.append("Слишком темно: добавьте освещение")
    if bright > p.brightness_max:
        hints.append("Слишком светло: уберите засветку")
    if abs(yaw) > p.yaw_max:
        hints.append("Поверните голову к камере")
    if not (p.pitch_min <= pitch <= p.pitch_max):
        hints.append("Держите голову прямо, не наклоняйте")
    return QualityReport(ok=not hints, metrics=metrics, hints=hints)
