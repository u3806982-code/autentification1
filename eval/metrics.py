"""Метрики верификации: FAR, FRR, EER, выбор порога по целевому FAR."""

from __future__ import annotations

import numpy as np


def far_at(impostor: np.ndarray, tau: float) -> float:
    return float(np.mean(impostor >= tau))


def frr_at(genuine: np.ndarray, tau: float) -> float:
    return float(np.mean(genuine < tau))


def tau_for_far(impostor: np.ndarray, far_target: float) -> float:
    """Наименьший порог tau с FAR(tau) <= far_target.

    FAR(tau) = доля импостерных оценок >= tau. Берём k = floor(far_target*N)
    допустимых ложных допусков; порог чуть выше (k+1)-й по величине оценки.
    """
    imp = np.sort(np.asarray(impostor, dtype=np.float64))[::-1]
    n = imp.size
    if n == 0:
        raise ValueError("empty impostor set")
    k = int(np.floor(far_target * n))
    if k >= n:
        return float(imp[-1])
    return float(np.nextafter(imp[k], np.inf))


def min_pairs_for_far(far_target: float, confidence: float = 0.95) -> int:
    """Правило трёх: при нуле ошибок верхняя граница FAR ~ 3/N (95%)."""
    return int(np.ceil(-np.log(1 - confidence) / far_target))


def roc(genuine: np.ndarray, impostor: np.ndarray, n: int = 2000):
    lo = min(genuine.min(), impostor.min())
    hi = max(genuine.max(), impostor.max())
    taus = np.linspace(lo, hi, n)
    imp = np.sort(impostor)
    gen = np.sort(genuine)
    far = 1.0 - np.searchsorted(imp, taus, side="left") / imp.size
    frr = np.searchsorted(gen, taus, side="left") / gen.size
    return taus, far, frr


def eer(genuine: np.ndarray, impostor: np.ndarray) -> tuple[float, float]:
    taus, far, frr = roc(genuine, impostor, 5000)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(taus[i])
