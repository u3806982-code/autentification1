"""Итоговое решающее правило (3.2.6) и коды причин отказа."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .threshold import adaptive_threshold


class Reason(str, Enum):
    OK = "OK"
    NONCE_INVALID = "NONCE_INVALID"
    CONTEXT_DENIED = "CONTEXT_DENIED"
    BAD_CREDENTIALS = "BAD_CREDENTIALS"
    LOCKED = "LOCKED"
    BAD_REQUEST = "BAD_REQUEST"
    NO_FACE = "NO_FACE"
    MULTIPLE_FACES = "MULTIPLE_FACES"
    QUALITY_LOW = "QUALITY_LOW"
    STATIC_SERIES = "STATIC_SERIES"
    LIVENESS_LOW = "LIVENESS_LOW"
    SIMILARITY_LOW = "SIMILARITY_LOW"
    NO_TEMPLATE = "NO_TEMPLATE"
    MODEL_VERSION_MISMATCH = "MODEL_VERSION_MISMATCH"
    SESSION_INVALID = "SESSION_INVALID"


@dataclass(frozen=True)
class Decision:
    ok: bool
    tau: float
    reasons: tuple[Reason, ...] = field(default_factory=tuple)


def decide(
    s: float,
    s_live: float,
    tau0: float,
    risk: float,
    k: float,
    s_min: float,
    tau_max: float,
) -> Decision:
    """Допуск только при s >= tau(r) И s_live >= s_min.

    Чистая функция: без БД, камеры и нейросети — тестируется изолированно.
    """
    tau = adaptive_threshold(tau0, risk, k, tau_max)
    reasons: list[Reason] = []
    if s_live < s_min:
        reasons.append(Reason.LIVENESS_LOW)
    if s < tau:
        reasons.append(Reason.SIMILARITY_LOW)
    return Decision(ok=not reasons, tau=tau, reasons=tuple(reasons) or (Reason.OK,))
