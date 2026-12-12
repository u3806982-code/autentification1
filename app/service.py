"""Сценарии сервиса: регистрация, вход, перепроверка сессии, интроспекция.

Модуль принятия решения: доступ выдаётся только при одновременном выполнении
условий "контекст соответствует политике, пароль верен, живость подтверждена,
сходство не ниже действующего порога". Дешёвые проверки выполняются первыми.
Клиенту возвращается единый отказ; детальная причина пишется в журнал.
"""

from __future__ import annotations

import hmac
import threading
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from sqlalchemy.orm import Session as DbSession

from app.audit.log import write_event
from app.config import Params, Settings
from app.decision.policy import Decision, Reason, decide
from app.decision.risk import (
    ContextObservation,
    RiskBreakdown,
    RiskWeightsT,
    in_allowed_networks,
    ip_segment,
    login_risk,
    session_risk,
)
from app.decision.similarity import build_template, similarity
from app.face.engine import FaceEngine
from app.face.frames import FrameDecodeError, decode_frame
from app.face.liveness import StubLiveness
from app.face.pipeline import SeriesResult, process_series
from app.face.quality import assess
from app.storage import repository as repo
from app.storage.crypto import (
    DUMMY_HASH,
    TemplateCipher,
    TemplateDecryptionError,
    hash_password,
    verify_password,
)
from app.storage.models import Session as SessionRow
from app.storage.models import Template, User
from app.timeutil import aware, utcnow

LOGIN_RE = re.compile(r"^[A-Za-z0-9._-]{3,64}$")
STATION_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

# Неудачи, которые учитываются в лимите попыток. Отказ по качеству кадра
# (FTA) не учитывается: он не даёт злоумышленнику информации о сходстве.
COUNTED_FAILURES = {
    Reason.BAD_CREDENTIALS,
    Reason.LIVENESS_LOW,
    Reason.SIMILARITY_LOW,
    Reason.STATIC_SERIES,
}

# Сценарии контекста для демонстрации адаптивного порога (только DEMO_MODE).
DEMO_SCENARIOS: dict[str, dict[str, Any]] = {
    "real": {},
    "office_day": {"hour": 11, "weekday": 2},
    "new_station_night": {"ip": "192.168.77.10", "station": "unknown-station", "hour": 2},
    "foreign_segment": {"ip": "203.0.113.5", "hour": 11, "weekday": 2},
}


@dataclass
class RequestContext:
    ip: str
    station: str
    scenario: str | None = None


@dataclass
class Outcome:
    ok: bool
    reason: Reason
    token: str | None = None
    expires_at: datetime | None = None
    state: str | None = None
    hints: list[str] = field(default_factory=list)
    debug: dict[str, Any] = field(default_factory=dict)


class AuthService:
    def __init__(self, params: Params, settings: Settings, engine: FaceEngine) -> None:
        self.p = params
        self.s = settings
        self.engine = engine
        self.cipher = TemplateCipher(settings.template_key, settings.template_key_id)
        self.tz = ZoneInfo(params.risk.timezone)
        self.weights = RiskWeightsT(**params.risk.weights.model_dump())
        self.stub = StubLiveness(settings.liveness_stub_value) if settings.liveness_mode == "stub" else None
        self._bio_slots = threading.BoundedSemaphore(settings.biometric_workers)

    # ------------------------------------------------------------ контекст

    def observe(self, ctx: RequestContext) -> ContextObservation:
        now_local = utcnow().astimezone(self.tz)
        station = ctx.station if STATION_RE.match(ctx.station or "") else "invalid-station"
        obs = {"ip": ctx.ip, "station": station, "hour": now_local.hour, "weekday": now_local.weekday()}
        if self.s.demo_mode and ctx.scenario in DEMO_SCENARIOS:
            obs.update(DEMO_SCENARIOS[ctx.scenario])
        return ContextObservation(**obs)

    def _context_allowed(self, obs: ContextObservation) -> bool:
        return in_allowed_networks(obs.ip, self.p.risk.allowed_networks)

    def _segment(self, ip: str) -> str:
        return ip_segment(ip, self.p.risk.ip_segment_prefix)

    # ------------------------------------------------------------ кадры

    def _decode(self, frames_b64: list[str], n_min: int, n_max: int) -> list[np.ndarray] | None:
        if not (n_min <= len(frames_b64) <= n_max):
            return None
        try:
            return [decode_frame(f, self.p.security.max_frame_bytes) for f in frames_b64]
        except FrameDecodeError:
            return None

    def _series(self, frames: list[np.ndarray], min_accepted: int, embed_max: int) -> SeriesResult:
        # Ограничение числа одновременно обрабатываемых серий: конвейер
        # упирается в CPU, без очереди параллельные запросы мешают друг другу.
        with self._bio_slots:
            return process_series(
                self.engine,
                frames,
                self.p,
                min_accepted=min_accepted,
                min_motion=self.p.login.min_motion,
                liveness_stub=self.stub,
                embed_max=embed_max,
            )

    # ------------------------------------------------------------ nonce / качество

    def issue_nonce(self, db: DbSession) -> tuple[str, datetime]:
        value, exp = repo.issue_nonce(db, self.p.security.nonce_ttl_seconds)
        db.commit()
        return value, exp

    def quality_preview(self, frame_b64: str) -> dict[str, Any]:
        """Подсказка пользователю до отправки серии. Решений не принимает."""
        try:
            img = decode_frame(frame_b64, self.p.security.max_frame_bytes)
        except FrameDecodeError:
            return {"face_found": False, "ok": False, "hints": ["Кадр не распознан"], "metrics": None}
        faces = self.engine.detect(img)
        if not faces:
            return {"face_found": False, "ok": False, "hints": ["Лицо не найдено"], "metrics": None, "bbox": None}
        if len(faces) > 1:
            return {"face_found": True, "ok": False, "hints": ["В кадре больше одного лица"], "metrics": None, "bbox": None}
        q = assess(img, faces[0], self.p.quality)
        h, w = img.shape[:2]
        x1, y1, x2, y2 = (float(v) for v in faces[0].bbox[:4])
        return {
            "face_found": True,
            "ok": q.ok,
            "hints": q.hints,
            "metrics": q.metrics,
            "bbox": [x1 / w, y1 / h, x2 / w, y2 / h],
        }

    # ------------------------------------------------------------ регистрация

    def enroll(
        self, db: DbSession, ctx: RequestContext, login: str, password: str, frames_b64: list[str], nonce: str
    ) -> Outcome:
        obs = self.observe(ctx)
        audit = {"event": "enroll", "login": login[:64], "ip": obs.ip, "station": obs.station}

        def deny(reason: Reason, hints: list[str] | None = None, **dbg: Any) -> Outcome:
            write_event(db, result="deny", reason=reason.value, **audit, details=dbg or None)
            db.commit()
            return Outcome(ok=False, reason=reason, hints=hints or [], debug=dbg)

        if not repo.consume_nonce(db, nonce):
            return deny(Reason.NONCE_INVALID)
        if not self._context_allowed(obs):
            return deny(Reason.CONTEXT_DENIED)
        if not LOGIN_RE.match(login) or len(password) < self.p.security.password_min_length:
            return deny(Reason.BAD_REQUEST, ["Логин 3–64 символа (латиница, цифры, . _ -), пароль не короче "
                                             f"{self.p.security.password_min_length} символов"])
        if repo.get_user(db, login) is not None:
            return deny(Reason.BAD_REQUEST, ["Логин уже занят"])
        frames = self._decode(frames_b64, self.p.enroll.frames_min, self.p.enroll.frames_max)
        if frames is None:
            return deny(Reason.BAD_REQUEST, ["Нужно от {} до {} кадров".format(self.p.enroll.frames_min, self.p.enroll.frames_max)])

        db.commit()  # nonce погашен; соединение с БД не удерживается на время биометрии
        series = self._series(frames, self.p.enroll.frames_min, embed_max=self.p.enroll.frames_max)
        dbg = {"series": series.summary(), "s_live": round(series.s_live, 4)}
        if series.reason != Reason.OK:
            return deny(series.reason, series.hints, **dbg)
        if series.s_live < self.p.decision.s_min:
            return deny(Reason.LIVENESS_LOW, ["Проверка живости не пройдена"], **dbg)

        e_ref, sim_mean, sim_var = build_template(series.embeddings)
        role = "user"
        if self.s.bootstrap_admin_login and login == self.s.bootstrap_admin_login:
            role = "admin"
        user = repo.create_user(db, login, hash_password(password), role)
        blob = self.cipher.encrypt(e_ref, user.id, self.engine.model_version)
        repo.save_template(
            db, user.id, blob, self.cipher.key_id, self.engine.model_version,
            series.accepted, sim_mean, sim_var,
        )
        repo.add_history(db, user.id, self._segment(obs.ip), obs.station, obs.hour, obs.weekday, True, "enroll")
        dbg.update({"template_sim_mean": round(sim_mean, 4), "template_sim_var": round(sim_var, 6), "role": role})
        write_event(db, result="allow", reason=Reason.OK.value, s_live=series.s_live, **audit, details=dbg)
        db.commit()
        return Outcome(ok=True, reason=Reason.OK, debug=dbg)

    # ------------------------------------------------------------ вход

    def _load_template(self, user: User) -> tuple[np.ndarray | None, Reason]:
        tpl: Template | None = user.template
        if tpl is None:
            return None, Reason.NO_TEMPLATE
        if tpl.model_version != self.engine.model_version:
            return None, Reason.MODEL_VERSION_MISMATCH
        try:
            return self.cipher.decrypt(tpl.ciphertext, user.id, tpl.model_version), Reason.OK
        except TemplateDecryptionError:
            return None, Reason.NO_TEMPLATE

    def login(
        self, db: DbSession, ctx: RequestContext, login: str, password: str, frames_b64: list[str], nonce: str
    ) -> Outcome:
        obs = self.observe(ctx)
        audit = {"event": "login", "login": login[:64], "ip": obs.ip, "station": obs.station}
        seg = self._segment(obs.ip) if _valid_ip(obs.ip) else "invalid"
        user: User | None = None
        p = self.p

        def finish(
            reason: Reason,
            *,
            s: float | None = None,
            s_live: float | None = None,
            risk: RiskBreakdown | None = None,
            decision: Decision | None = None,
            hints: list[str] | None = None,
            extra: dict[str, Any] | None = None,
        ) -> Outcome:
            dbg: dict[str, Any] = {"reason": reason.value, "scenario": ctx.scenario, "context": obs.__dict__}
            if s is not None:
                dbg["s"] = round(s, 4)
            if s_live is not None:
                dbg["s_live"] = round(s_live, 4)
            if risk is not None:
                dbg["risk"] = risk.as_dict()
            if decision is not None:
                dbg.update({"tau": round(decision.tau, 4), "tau0": p.decision.tau0, "k": p.decision.k,
                            "tau_max": p.decision.tau_max, "s_min": p.decision.s_min,
                            "reasons": [r.value for r in decision.reasons]})
            if extra:
                dbg.update(extra)
            ok = reason == Reason.OK
            token = exp = None
            if user is not None:
                if ok:
                    repo.reset_failures(db, user)
                    token, srow = repo.create_session(
                        db, user.id, p.session.ttl_seconds, risk.r if risk else 0.0, seg, obs.station
                    )
                    exp = srow.expires_at
                    repo.add_history(db, user.id, seg, obs.station, obs.hour, obs.weekday, True, "login")
                elif reason in COUNTED_FAILURES:
                    repo.register_failure(
                        db, user, p.security.lockout_threshold,
                        p.security.lockout_base_seconds, p.security.lockout_max_seconds,
                    )
                    repo.add_history(db, user.id, seg, obs.station, obs.hour, obs.weekday, False, "login")
            write_event(
                db, result="allow" if ok else "deny", reason=reason.value, s=s, s_live=s_live,
                risk=risk.r if risk else None, tau=decision.tau if decision else None,
                **audit, details={k: v for k, v in dbg.items() if k not in ("reason",)},
            )
            db.commit()
            return Outcome(ok=ok, reason=reason, token=token, expires_at=exp, hints=hints or [], debug=dbg)

        # 1. Одноразовый nonce: защита от повторной отправки перехваченного запроса.
        if not repo.consume_nonce(db, nonce):
            return finish(Reason.NONCE_INVALID)
        # 2. Контекст: жёсткое правило сетевых сегментов.
        if not self._context_allowed(obs):
            return finish(Reason.CONTEXT_DENIED)
        # 3. Пароль (до биометрии). Для неизвестного логина хэш всё равно
        #    проверяется, чтобы время ответа не выдавало существование логина.
        user = repo.get_user(db, login) if LOGIN_RE.match(login or "") else None
        if user is None:
            verify_password(DUMMY_HASH, password or "")
            return finish(Reason.BAD_CREDENTIALS)
        if user.status != "active" or repo.is_locked(user):
            return finish(Reason.LOCKED)
        if not verify_password(user.credential.password_hash, password or ""):
            return finish(Reason.BAD_CREDENTIALS)
        # 4. Кадры и биометрический конвейер.
        frames = self._decode(frames_b64, p.login.frames_min, p.login.frames_max)
        if frames is None:
            return finish(Reason.BAD_REQUEST, hints=[f"Нужно от {p.login.frames_min} до {p.login.frames_max} кадров"])
        e_ref, tpl_reason = self._load_template(user)
        if e_ref is None:
            return finish(tpl_reason)
        db.commit()  # nonce погашен; соединение с БД не удерживается на время биометрии
        series = self._series(frames, 1, embed_max=p.login.embed_frames)
        extra = {"series": series.summary()}
        if series.reason not in (Reason.OK, Reason.STATIC_SERIES):
            return finish(series.reason, hints=series.hints, extra=extra)
        s = similarity(e_ref, series.query_embedding())
        # 5. Контекстный риск и адаптивный порог.
        risk = login_risk(
            obs,
            repo.load_history(db, user.id),
            repo.recent_failures(db, user.id, p.risk.failure_window_hours),
            weights=self.weights,
            work_hours=tuple(p.risk.work_hours),
            cold_start_n=p.risk.cold_start_n,
            lockout_threshold=p.security.lockout_threshold,
            ip_prefix=p.risk.ip_segment_prefix,
        )
        decision = decide(s, series.s_live, p.decision.tau0, risk.r, p.decision.k, p.decision.s_min, p.decision.tau_max)
        if series.reason == Reason.STATIC_SERIES:
            reason = Reason.STATIC_SERIES
        else:
            reason = Reason.OK if decision.ok else decision.reasons[0]
        return finish(reason, s=s, s_live=series.s_live, risk=risk, decision=decision, extra=extra)

    # ------------------------------------------------------------ длительная сессия

    def _session_active(self, row: SessionRow, now: datetime) -> bool:
        if row.state != "active" or aware(row.expires_at) <= now:
            return False
        limit = timedelta(seconds=self.p.session.verify_interval_seconds * self.p.session.verify_grace_factor)
        return now - aware(row.last_verified_at) <= limit

    def verify_session(
        self, db: DbSession, ctx: RequestContext, token: str, frames_b64: list[str], nonce: str
    ) -> Outcome:
        obs = self.observe(ctx)
        now = utcnow()
        row = repo.get_session(db, token)
        user = db.get(User, row.user_id) if row else None
        audit = {"event": "session_verify", "login": user.login if user else None, "ip": obs.ip, "station": obs.station}

        def done(reason: Reason, state: str | None, **kw: Any) -> Outcome:
            dbg = {"reason": reason.value, "state": state, "scenario": ctx.scenario, "context": obs.__dict__}
            dbg.update({k: v for k, v in kw.items() if k not in ("s", "s_live", "risk", "tau")})
            for key in ("s", "s_live", "tau"):
                if kw.get(key) is not None:
                    dbg[key] = round(kw[key], 4)
            if kw.get("risk") is not None:
                dbg["risk"] = kw["risk"].as_dict()
            write_event(
                db, result="allow" if reason == Reason.OK else "deny", reason=reason.value,
                s=kw.get("s"), s_live=kw.get("s_live"), risk=kw["risk"].r if kw.get("risk") else None,
                tau=kw.get("tau"), **audit, details={"state": state, **({"series": kw["series"]} if "series" in kw else {})},
            )
            db.commit()
            return Outcome(ok=reason == Reason.OK, reason=reason, state=state, debug=dbg)

        if not repo.consume_nonce(db, nonce):
            return done(Reason.NONCE_INVALID, row.state if row else None)
        if row is None or user is None or row.state == "revoked" or aware(row.expires_at) <= now:
            return done(Reason.SESSION_INVALID, row.state if row else None)
        if not self._context_allowed(obs):
            row.state, row.state_reason = "revoked", Reason.CONTEXT_DENIED.value
            return done(Reason.CONTEXT_DENIED, row.state)
        frames = self._decode(frames_b64, 1, self.p.login.frames_max)
        if frames is None:
            return done(Reason.BAD_REQUEST, row.state)
        e_ref, tpl_reason = self._load_template(user)
        db.commit()  # соединение с БД не удерживается на время биометрии
        series = self._series(frames, 1, embed_max=self.p.login.embed_frames)
        if series.reason == Reason.NO_FACE:
            # Пользователь отошёл: сессия ждёт повторной проверки.
            row.state, row.state_reason = "suspended", "FACE_ABSENT"
            return done(Reason.NO_FACE, row.state, series=series.summary())
        if series.reason in (Reason.QUALITY_LOW, Reason.MULTIPLE_FACES):
            # Состояние не меняется, но и last_verified не продлевается.
            return done(series.reason, row.state, series=series.summary(), hints=series.hints)
        if e_ref is None:
            row.state, row.state_reason = "revoked", tpl_reason.value
            return done(tpl_reason, row.state)
        s = similarity(e_ref, series.query_embedding())
        risk = session_risk(
            obs, row.ip_segment, row.station,
            (now - aware(row.last_verified_at)).total_seconds(),
            weights=self.weights, work_hours=tuple(self.p.risk.work_hours),
            t_max_seconds=self.p.session.t_max_seconds, ip_prefix=self.p.risk.ip_segment_prefix,
        )
        d = decide(s, series.s_live, self.p.decision.tau0, risk.r, self.p.decision.k,
                   self.p.decision.s_min, self.p.decision.tau_max)
        reason = Reason.STATIC_SERIES if series.reason == Reason.STATIC_SERIES else (
            Reason.OK if d.ok else d.reasons[0])
        if reason == Reason.OK:
            row.state, row.state_reason = "active", None
            row.last_verified_at = now
            row.risk = risk.r
        else:
            row.state, row.state_reason = "revoked", reason.value
        return done(reason, row.state, s=s, s_live=series.s_live, risk=risk, tau=d.tau,
                    series=series.summary(), tau0=self.p.decision.tau0, s_min=self.p.decision.s_min)

    # ------------------------------------------------------------ интроспекция / отзыв

    def check_client_secret(self, presented: str | None) -> bool:
        return bool(presented) and hmac.compare_digest(presented.encode(), self.s.cad_client_secret.encode())

    def introspect(self, db: DbSession, token: str) -> dict[str, Any]:
        row = repo.get_session(db, token)
        now = utcnow()
        if row is None or not self._session_active(row, now):
            return {"active": False}
        user = db.get(User, row.user_id)
        return {
            "active": True,
            "sub": user.login,
            "exp": int(aware(row.expires_at).timestamp()),
            "iat": int(aware(row.issued_at).timestamp()),
            "last_verified": int(aware(row.last_verified_at).timestamp()),
        }

    def bearer_user(self, db: DbSession, token: str | None) -> tuple[User, SessionRow] | None:
        row = repo.get_session(db, token)
        if row is None or not self._session_active(row, utcnow()):
            return None
        user = db.get(User, row.user_id)
        return (user, row) if user else None

    def revoke(self, db: DbSession, actor: User, actor_session: SessionRow, login: str | None, ip: str) -> bool:
        if login and login != actor.login:
            if actor.role != "admin":
                return False
            target = repo.get_user(db, login)
            if target is None:
                return False
            n = repo.revoke_user_sessions(db, target.id, "ADMIN_REVOKE")
            write_event(db, event="session_revoke", result="allow", reason="ADMIN_REVOKE", login=login, ip=ip,
                        details={"by": actor.login, "sessions": n})
        else:
            actor_session.state, actor_session.state_reason = "revoked", "LOGOUT"
            write_event(db, event="session_revoke", result="allow", reason="LOGOUT", login=actor.login, ip=ip)
        db.commit()
        return True


def _valid_ip(ip: str) -> bool:
    import ipaddress

    try:
        ipaddress.ip_address(ip)
        return True
    except ValueError:
        return False
