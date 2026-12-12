"""Журнал событий аутентификации с цепочкой хэшей.

Каждая запись хранит hash = sha256(prev_hash || канонический JSON полей).
Изменение или удаление любой записи нарушает цепочку и обнаруживается
verify_chain(). Эмбеддинги и кадры в журнал не пишутся никогда.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.orm import Session as DbSession

from app.storage.models import AuditLog
from app.timeutil import aware, utcnow

GENESIS = "0" * 64
_FORBIDDEN_KEYS = {"embedding", "template", "frames", "frame", "vector", "image"}


def _canonical(rec: dict[str, Any]) -> bytes:
    return json.dumps(rec, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def _record_fields(row: AuditLog) -> dict[str, Any]:
    return {
        "seq": row.seq,
        "ts": aware(row.ts).isoformat(),
        "event": row.event,
        "login": row.login,
        "ip": row.ip,
        "station": row.station,
        "result": row.result,
        "reason": row.reason,
        "s": row.s,
        "s_live": row.s_live,
        "risk": row.risk,
        "tau": row.tau,
        "details": row.details,
    }


def _r(x: float | None) -> float | None:
    return None if x is None else round(float(x), 6)


def write_event(
    db: DbSession,
    *,
    event: str,
    result: str,
    reason: str,
    login: str | None = None,
    ip: str | None = None,
    station: str | None = None,
    s: float | None = None,
    s_live: float | None = None,
    risk: float | None = None,
    tau: float | None = None,
    details: dict[str, Any] | None = None,
) -> AuditLog:
    if details:
        bad = _FORBIDDEN_KEYS.intersection(details)
        if bad:
            raise ValueError(f"biometric data must not be logged: {sorted(bad)}")
    if db.get_bind().dialect.name == "postgresql":
        # Сериализация записи журнала между экземплярами Auth API.
        db.execute(text("SELECT pg_advisory_xact_lock(7331001)"))
    last = db.execute(select(AuditLog).order_by(AuditLog.seq.desc()).limit(1)).scalar_one_or_none()
    row = AuditLog(
        seq=(last.seq + 1) if last else 1,
        ts=utcnow().replace(microsecond=0),
        event=event,
        login=login,
        ip=ip,
        station=station,
        result=result,
        reason=reason,
        s=_r(s),
        s_live=_r(s_live),
        risk=_r(risk),
        tau=_r(tau),
        details=json.dumps(details, ensure_ascii=False, sort_keys=True) if details else None,
        prev_hash=last.hash if last else GENESIS,
        hash="",
    )
    row.hash = hashlib.sha256(row.prev_hash.encode() + _canonical(_record_fields(row))).hexdigest()
    db.add(row)
    db.flush()
    return row


def verify_chain(db: DbSession) -> tuple[bool, int | None]:
    """Возвращает (True, None) или (False, seq первой испорченной записи)."""
    prev = GENESIS
    expected_seq = 1
    for row in db.execute(select(AuditLog).order_by(AuditLog.seq)).scalars():
        if row.seq != expected_seq or row.prev_hash != prev:
            return False, row.seq
        h = hashlib.sha256(row.prev_hash.encode() + _canonical(_record_fields(row))).hexdigest()
        if h != row.hash:
            return False, row.seq
        prev = row.hash
        expected_seq += 1
    return True, None


def to_public(row: AuditLog) -> dict[str, Any]:
    d = _record_fields(row)
    d["details"] = json.loads(row.details) if row.details else None
    return d
