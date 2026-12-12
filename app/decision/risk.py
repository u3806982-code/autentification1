"""Контекстный риск r в [0; 1] (глава 3.2.5).

r = w_ip * r_ip + w_t * r_t + w_beh * r_beh,  w_ip + w_t + w_beh = 1.

Составляющие:
  r_ip  — новизна сетевого сегмента и станции: 0 (оба известны), 0.5 (одно
          новое), 1 (оба новые). "Известны" = встречались в успешных входах.
  r_t   — время: 1 вне рабочих часов политики; 0.5 в рабочие часы, но вне
          типичных часов пользователя (только после холодного старта); иначе 0.
  r_beh — поведение. При входе: max(r_fail, r_anom), где r_fail — доля
          неудачных попыток за окно относительно порога блокировки, r_anom —
          аномальность времени входа по IsolationForest. В сессии:
          r_ses = min(1, t / T_max), t — время с последней успешной проверки.

Холодный старт: пока успешных входов в истории меньше N, r_anom не
вычисляется (модель на малой выборке недостоверна), r_beh = r_fail; типичные
часы пользователя тоже не учитываются. Веса при этом не меняются: составляющая
r_beh остаётся определённой за счёт r_fail.

Все функции чистые: на вход — наблюдение и история, без обращения к БД.
"""

from __future__ import annotations

import ipaddress
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ContextObservation:
    ip: str
    station: str
    hour: int       # 0..23, локальное время предприятия
    weekday: int    # 0 = понедельник


@dataclass(frozen=True)
class HistoryEntry:
    ip_segment: str
    station: str
    hour: int
    weekday: int
    success: bool


@dataclass(frozen=True)
class RiskWeightsT:
    ip: float
    time: float
    behavior: float


@dataclass(frozen=True)
class RiskBreakdown:
    r: float
    r_ip: float
    r_time: float
    r_beh: float
    r_fail: float | None
    r_anom: float | None
    r_ses: float | None
    cold_start: bool

    def as_dict(self) -> dict:
        return {
            "r": round(self.r, 4),
            "r_ip": self.r_ip,
            "r_time": self.r_time,
            "r_beh": round(self.r_beh, 4),
            "r_fail": None if self.r_fail is None else round(self.r_fail, 4),
            "r_anom": None if self.r_anom is None else round(self.r_anom, 4),
            "r_ses": None if self.r_ses is None else round(self.r_ses, 4),
            "cold_start": self.cold_start,
        }


def ip_segment(ip: str, prefix: int) -> str:
    addr = ipaddress.ip_address(ip)
    if addr.version == 6:
        prefix = 64  # для IPv6 сегментом считается подсеть /64
    net = ipaddress.ip_network(f"{addr}/{prefix}", strict=False)
    return str(net)


def in_allowed_networks(ip: str, networks: Sequence[str]) -> bool:
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    for n in networks:
        net = ipaddress.ip_network(n, strict=False)
        if addr.version == net.version and addr in net:
            return True
    return False


def _successes(history: Sequence[HistoryEntry]) -> list[HistoryEntry]:
    return [h for h in history if h.success]


def is_cold_start(history: Sequence[HistoryEntry], n: int) -> bool:
    return len(_successes(history)) < n


def r_ip(obs: ContextObservation, history: Sequence[HistoryEntry], prefix: int) -> float:
    ok = _successes(history)
    seg = ip_segment(obs.ip, prefix)
    seg_known = any(h.ip_segment == seg for h in ok)
    st_known = any(h.station == obs.station for h in ok)
    return (0.0 if seg_known else 0.5) + (0.0 if st_known else 0.5)


def _hour_distance(a: int, b: int) -> int:
    d = abs(a - b) % 24
    return min(d, 24 - d)


def r_time(
    hour: int,
    work_hours: tuple[int, int],
    history: Sequence[HistoryEntry],
    cold_start: bool,
) -> float:
    start, end = work_hours
    if not (start <= hour < end):
        return 1.0
    if cold_start:
        return 0.0
    typical = {h.hour for h in _successes(history)}
    if any(_hour_distance(hour, t) <= 1 for t in typical):
        return 0.0
    return 0.5


def r_fail(recent_failures: int, lockout_threshold: int) -> float:
    if recent_failures <= 0:
        return 0.0
    return min(1.0, recent_failures / float(lockout_threshold))


def _time_features(hour: int, weekday: int) -> list[float]:
    angle = 2.0 * math.pi * hour / 24.0
    return [math.sin(angle), math.cos(angle), 1.0 if weekday >= 5 else 0.0]


def r_anomaly(obs: ContextObservation, history: Sequence[HistoryEntry], seed: int = 0) -> float:
    """Аномальность времени входа по IsolationForest, обученному на успешных входах.

    score_samples в sklearn ~ -s(x), где s(x) in (0, 1]; s ~ 0.5 — норма,
    s -> 1 — аномалия. Отображение: r_anom = clip((s - 0.5) / 0.5, 0, 1).
    """
    from sklearn.ensemble import IsolationForest

    ok = _successes(history)
    if len(ok) < 2:
        return 0.0
    x_train = np.array([_time_features(h.hour, h.weekday) for h in ok], dtype=np.float64)
    model = IsolationForest(n_estimators=100, random_state=seed, contamination="auto")
    model.fit(x_train)
    s = -float(model.score_samples(np.array([_time_features(obs.hour, obs.weekday)]))[0])
    return float(np.clip((s - 0.5) / 0.5, 0.0, 1.0))


def _combine(w: RiskWeightsT, a: float, b: float, c: float) -> float:
    return float(np.clip(w.ip * a + w.time * b + w.behavior * c, 0.0, 1.0))


def login_risk(
    obs: ContextObservation,
    history: Sequence[HistoryEntry],
    recent_failures: int,
    *,
    weights: RiskWeightsT,
    work_hours: tuple[int, int],
    cold_start_n: int,
    lockout_threshold: int,
    ip_prefix: int,
) -> RiskBreakdown:
    cold = is_cold_start(history, cold_start_n)
    rip = r_ip(obs, history, ip_prefix)
    rt = r_time(obs.hour, work_hours, history, cold)
    rf = r_fail(recent_failures, lockout_threshold)
    ra = None if cold else r_anomaly(obs, history)
    rb = rf if ra is None else max(rf, ra)
    return RiskBreakdown(
        r=_combine(weights, rip, rt, rb),
        r_ip=rip, r_time=rt, r_beh=rb, r_fail=rf, r_anom=ra, r_ses=None, cold_start=cold,
    )


def session_risk(
    obs: ContextObservation,
    login_segment: str,
    login_station: str,
    seconds_since_verify: float,
    *,
    weights: RiskWeightsT,
    work_hours: tuple[int, int],
    t_max_seconds: float,
    ip_prefix: int,
) -> RiskBreakdown:
    """Риск в длительной сессии: смена сегмента/станции относительно входа,
    время суток по политике и r_ses = min(1, t / T_max)."""
    seg_changed = ip_segment(obs.ip, ip_prefix) != login_segment
    st_changed = obs.station != login_station
    rip = (0.5 if seg_changed else 0.0) + (0.5 if st_changed else 0.0)
    start, end = work_hours
    rt = 0.0 if start <= obs.hour < end else 1.0
    rs = float(min(1.0, max(0.0, seconds_since_verify) / t_max_seconds))
    return RiskBreakdown(
        r=_combine(weights, rip, rt, rs),
        r_ip=rip, r_time=rt, r_beh=rs, r_fail=None, r_anom=None, r_ses=rs, cold_start=False,
    )
