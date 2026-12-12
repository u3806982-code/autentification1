"""Доступ к хранилищу. Единственная точка работы с БД для Auth API."""

from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timedelta

from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session as DbSession

from app.decision.risk import HistoryEntry
from app.timeutil import aware, utcnow

from .models import ContextHistory, Credential, Nonce, Session, Template, User


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


# ---------- пользователи ----------

def get_user(db: DbSession, login: str) -> User | None:
    return db.execute(select(User).where(User.login == login)).scalar_one_or_none()


def create_user(db: DbSession, login: str, password_hash: str, role: str) -> User:
    now = utcnow()
    user = User(login=login, role=role, status="active", failed_attempts=0, created_at=now)
    db.add(user)
    db.flush()
    db.add(Credential(user_id=user.id, password_hash=password_hash, updated_at=now))
    db.flush()
    return user


def save_template(
    db: DbSession,
    user_id: int,
    ciphertext: bytes,
    key_id: str,
    model_version: str,
    frames_used: int,
    sim_mean: float,
    sim_var: float,
) -> None:
    existing = db.get(Template, user_id)
    if existing:
        db.delete(existing)
        db.flush()
    db.add(
        Template(
            user_id=user_id,
            ciphertext=ciphertext,
            key_id=key_id,
            model_version=model_version,
            frames_used=frames_used,
            sim_mean=sim_mean,
            sim_var=sim_var,
            updated_at=utcnow(),
        )
    )
    db.flush()


def register_failure(
    db: DbSession, user: User, threshold: int, base_s: float, max_s: float
) -> None:
    """Учёт неудачи. Начиная с порога — блокировка с удвоением задержки."""
    user.failed_attempts += 1
    over = user.failed_attempts - threshold
    if over >= 0:
        delay = min(max_s, base_s * (2 ** over))
        user.locked_until = utcnow() + timedelta(seconds=delay)
    db.flush()


def reset_failures(db: DbSession, user: User) -> None:
    user.failed_attempts = 0
    user.locked_until = None
    db.flush()


def is_locked(user: User, now: datetime | None = None) -> bool:
    lu = aware(user.locked_until)
    return lu is not None and lu > (now or utcnow())


# ---------- одноразовые nonce ----------

def issue_nonce(db: DbSession, ttl_s: int) -> tuple[str, datetime]:
    now = utcnow()
    db.execute(delete(Nonce).where(Nonce.expires_at < now - timedelta(minutes=10)))
    value = secrets.token_urlsafe(24)
    exp = now + timedelta(seconds=ttl_s)
    db.add(Nonce(value=value, expires_at=exp, used=False))
    db.flush()
    return value, exp


def consume_nonce(db: DbSession, value: str | None) -> bool:
    """Атомарно гасит nonce. Повторное использование и просрочка -> False."""
    if not value or len(value) > 64:
        return False
    res = db.execute(
        update(Nonce)
        .where(Nonce.value == value, Nonce.used.is_(False), Nonce.expires_at >= utcnow())
        .values(used=True)
    )
    return res.rowcount == 1


# ---------- история контекста ----------

def load_history(db: DbSession, user_id: int, limit: int = 200) -> list[HistoryEntry]:
    rows = db.execute(
        select(ContextHistory)
        .where(ContextHistory.user_id == user_id)
        .order_by(ContextHistory.ts.desc())
        .limit(limit)
    ).scalars()
    return [
        HistoryEntry(ip_segment=r.ip_segment, station=r.station, hour=r.hour, weekday=r.weekday, success=r.success)
        for r in rows
    ]


def add_history(
    db: DbSession, user_id: int, ip_segment: str, station: str, hour: int, weekday: int, success: bool, kind: str
) -> None:
    db.add(
        ContextHistory(
            user_id=user_id, ts=utcnow(), ip_segment=ip_segment, station=station,
            hour=hour, weekday=weekday, success=success, kind=kind,
        )
    )
    db.flush()


def recent_failures(db: DbSession, user_id: int, window_h: int) -> int:
    since = utcnow() - timedelta(hours=window_h)
    return int(
        db.execute(
            select(func.count())
            .select_from(ContextHistory)
            .where(
                ContextHistory.user_id == user_id,
                ContextHistory.success.is_(False),
                ContextHistory.ts >= since,
            )
        ).scalar_one()
    )


# ---------- сессии ----------

def create_session(
    db: DbSession, user_id: int, ttl_s: int, risk: float, ip_segment: str, station: str
) -> tuple[str, Session]:
    token = secrets.token_urlsafe(32)
    now = utcnow()
    s = Session(
        token_hash=token_hash(token), user_id=user_id, state="active", state_reason=None,
        issued_at=now, expires_at=now + timedelta(seconds=ttl_s), last_verified_at=now,
        risk=risk, ip_segment=ip_segment, station=station,
    )
    db.add(s)
    db.flush()
    return token, s


def get_session(db: DbSession, token: str | None) -> Session | None:
    if not token or len(token) > 128:
        return None
    return db.execute(select(Session).where(Session.token_hash == token_hash(token))).scalar_one_or_none()


def list_sessions(db: DbSession, limit: int = 100) -> list[tuple[Session, str]]:
    rows = db.execute(
        select(Session, User.login).join(User, User.id == Session.user_id).order_by(Session.issued_at.desc()).limit(limit)
    ).all()
    return [(r[0], r[1]) for r in rows]


def revoke_user_sessions(db: DbSession, user_id: int, reason: str) -> int:
    res = db.execute(
        update(Session)
        .where(Session.user_id == user_id, Session.state != "revoked")
        .values(state="revoked", state_reason=reason)
    )
    return res.rowcount
