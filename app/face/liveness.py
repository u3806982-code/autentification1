"""Модуль живости: liveness(frames) -> s_live in [0, 1].

Два режима (выбирается в конфигурации):
  * model — пассивная модель InsightFace liveness по каждому кадру, итог —
    медиана по принятым кадрам, умноженная на признак динамики серии;
  * stub  — фиксированное значение, для тестов логики решения.

Признак динамики: серия из нескольких кадров, в которой лицо не сдвинулось ни
на пиксель и изображение не изменилось, — это вброс одного статичного кадра
(подменённый агент). Для такой серии s_live = 0.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def series_motion(frames: Sequence[np.ndarray]) -> float:
    """Средняя абсолютная разность соседних кадров в оттенках серого, 0..255."""
    if len(frames) < 2:
        return 0.0
    diffs = []
    for a, b in zip(frames, frames[1:]):
        if a.shape != b.shape:
            return 255.0
        diffs.append(float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16)))))
    return float(np.mean(diffs))


def aggregate_liveness(scores: Sequence[float | None], motion: float, min_motion: float) -> float:
    valid = [s for s in scores if s is not None]
    if not valid:
        return 0.0
    if len(scores) > 1 and motion < min_motion:
        return 0.0
    return float(np.clip(np.median(valid), 0.0, 1.0))


class StubLiveness:
    def __init__(self, value: float) -> None:
        self.value = value
