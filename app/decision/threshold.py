"""Адаптивный порог сходства (новизна работы)."""

from __future__ import annotations


def adaptive_threshold(tau0: float, risk: float, k: float, tau_max: float) -> float:
    """tau(r) = min(tau0 + k*r, tau_max).

    Порог только ужесточается с ростом риска и никогда не опускается ниже tau0.
    """
    if not 0.0 <= risk <= 1.0:
        raise ValueError(f"risk must be in [0, 1], got {risk}")
    if k < 0:
        raise ValueError("k must be non-negative")
    if tau_max < tau0:
        raise ValueError("tau_max must be >= tau0")
    return min(tau0 + k * risk, tau_max)
