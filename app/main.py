"""Auth API: FastAPI-приложение и маршруты."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session as DbSession

from app.audit.log import to_public, verify_chain
from app.config import Params, Settings, get_params, load_settings
from app.decision.policy import Reason
from app.face.engine import FaceEngine, build_engine
from app.service import DEMO_SCENARIOS, AuthService, Outcome, RequestContext
from app.storage import repository as repo
from app.storage.db import init_db, make_engine, make_session_factory
from app.storage.models import AuditLog
from app.timeutil import aware

log = logging.getLogger("auth")
WEB = Path(__file__).resolve().parent / "web"

# Единый текст отказа: клиент не узнаёт, какой фактор не прошёл.
DENIAL_MESSAGE = "Доступ отклонён"
HINT_REASONS = {Reason.QUALITY_LOW, Reason.NO_FACE, Reason.MULTIPLE_FACES, Reason.BAD_REQUEST}


class EnrollIn(BaseModel):
    login: str = Field(max_length=64)
    password: str = Field(max_length=256)
    frames: list[str] = Field(max_length=16)
    nonce: str = Field(max_length=64)
    station: str = Field(default="unknown", max_length=64)
    scenario: str | None = Field(default=None, max_length=32)


class LoginIn(EnrollIn):
    pass


class VerifyIn(BaseModel):
    frames: list[str] = Field(max_length=8)
    nonce: str = Field(max_length=64)
    station: str = Field(default="unknown", max_length=64)
    scenario: str | None = Field(default=None, max_length=32)


class QualityIn(BaseModel):
    frame: str


class IntrospectIn(BaseModel):
    token: str = Field(max_length=128)


class RevokeIn(BaseModel):
    login: str | None = Field(default=None, max_length=64)


def _client_ip(request: Request, settings: Settings) -> str:
    if settings.trust_proxy_headers:
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()
    return request.client.host if request.client else "0.0.0.0"


def _bearer(authorization: str | None) -> str | None:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


def create_app(
    params: Params | None = None,
    settings: Settings | None = None,
    engine: FaceEngine | None = None,
) -> FastAPI:
    params = params or get_params()
    settings = settings or load_settings()
    if engine is None:
        engine = build_engine(
            settings.face_engine,
            name=params.model.name,
            model_version=params.model.version,
            root=settings.model_root,
            det_size=params.model.det_size,
        )
    db_engine = make_engine(settings.database_url)
    init_db(db_engine)
    SessionFactory = make_session_factory(db_engine)
    service = AuthService(params, settings, engine)

    app = FastAPI(title="Сервис двухфакторной аутентификации", version="1.0.0")
    app.state.service = service
    app.state.settings = settings
    app.state.params = params
    app.mount("/static", StaticFiles(directory=WEB / "static"), name="static")
    templates = Jinja2Templates(directory=WEB / "templates")

    def get_db() -> Iterator[DbSession]:
        db = SessionFactory()
        try:
            yield db
        finally:
            db.close()

    def ctx_of(request: Request, station: str, scenario: str | None) -> RequestContext:
        return RequestContext(ip=_client_ip(request, settings), station=station, scenario=scenario)

    def respond(out: Outcome, *, success_body: dict[str, Any]) -> JSONResponse:
        if out.ok:
            body = {"status": "ok", **success_body}
            code = 200
        else:
            body = {"status": "denied", "message": DENIAL_MESSAGE}
            # Подсказки только о качестве съёмки: они не раскрывают результат
            # сравнения и нужны легитимному пользователю.
            if out.reason in HINT_REASONS and out.hints:
                body["hints"] = out.hints
            code = 401
        if settings.demo_mode:
            body["debug"] = out.debug | {"reason": out.reason.value}
        return JSONResponse(body, status_code=code)

    def require_admin(db: DbSession, authorization: str | None):
        found = service.bearer_user(db, _bearer(authorization))
        if found is None or found[0].role != "admin":
            raise HTTPException(status_code=403, detail="forbidden")
        return found

    # ---------------------------------------------------------------- API

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model_version": engine.model_version, "demo_mode": settings.demo_mode}

    @app.get("/config/public")
    def public_config() -> dict[str, Any]:
        return {
            "enroll_frames": params.enroll.frames_max,
            "login_frames": params.login.frames_max,
            "verify_interval_seconds": params.session.verify_interval_seconds,
            "demo_mode": settings.demo_mode,
            "scenarios": list(DEMO_SCENARIOS) if settings.demo_mode else [],
        }

    @app.get("/nonce")
    def nonce(db: DbSession = Depends(get_db)) -> dict[str, Any]:
        value, exp = service.issue_nonce(db)
        return {"nonce": value, "expires_at": aware(exp).isoformat()}

    @app.post("/quality")
    def quality(body: QualityIn) -> dict[str, Any]:
        return service.quality_preview(body.frame)

    @app.post("/enroll")
    def enroll(body: EnrollIn, request: Request, db: DbSession = Depends(get_db)) -> JSONResponse:
        out = service.enroll(db, ctx_of(request, body.station, body.scenario),
                             body.login, body.password, body.frames, body.nonce)
        if not out.ok:
            body_ = {"status": "denied", "message": "Регистрация не выполнена", "hints": out.hints}
            if settings.demo_mode:
                body_["debug"] = out.debug | {"reason": out.reason.value}
            return JSONResponse(body_, status_code=400)
        return respond(out, success_body={"login": body.login})

    @app.post("/login")
    def login(body: LoginIn, request: Request, db: DbSession = Depends(get_db)) -> JSONResponse:
        out = service.login(db, ctx_of(request, body.station, body.scenario),
                            body.login, body.password, body.frames, body.nonce)
        return respond(out, success_body={
            "token": out.token,
            "expires_at": aware(out.expires_at).isoformat() if out.expires_at else None,
        })

    @app.post("/session/verify")
    def session_verify(
        body: VerifyIn, request: Request, authorization: str | None = Header(default=None),
        db: DbSession = Depends(get_db),
    ) -> JSONResponse:
        token = _bearer(authorization) or ""
        out = service.verify_session(db, ctx_of(request, body.station, body.scenario), token, body.frames, body.nonce)
        resp = {"status": "ok" if out.ok else "denied", "state": out.state}
        if not out.ok and out.reason in HINT_REASONS and out.hints:
            resp["hints"] = out.hints
        if settings.demo_mode:
            resp["debug"] = out.debug
        return JSONResponse(resp, status_code=200 if out.ok else 401)

    @app.post("/introspect")
    def introspect(
        body: IntrospectIn, x_client_secret: str | None = Header(default=None),
        db: DbSession = Depends(get_db),
    ) -> dict[str, Any]:
        # Интроспекция доступна только доверенному клиенту (САПР), RFC 7662 п.2.1.
        if not service.check_client_secret(x_client_secret):
            raise HTTPException(status_code=401, detail="client authentication required")
        return service.introspect(db, body.token)

    @app.post("/session/revoke")
    def revoke(
        body: RevokeIn, request: Request, authorization: str | None = Header(default=None),
        db: DbSession = Depends(get_db),
    ) -> dict[str, Any]:
        found = service.bearer_user(db, _bearer(authorization))
        if found is None:
            raise HTTPException(status_code=401, detail="unauthorized")
        user, srow = found
        if not service.revoke(db, user, srow, body.login, _client_ip(request, settings)):
            raise HTTPException(status_code=403, detail="forbidden")
        return {"status": "ok"}

    @app.get("/me")
    def me(authorization: str | None = Header(default=None), db: DbSession = Depends(get_db)) -> dict[str, Any]:
        found = service.bearer_user(db, _bearer(authorization))
        if found is None:
            raise HTTPException(status_code=401, detail="unauthorized")
        return {"login": found[0].login, "role": found[0].role}

    @app.get("/audit")
    def audit(
        limit: int = 100, login: str | None = None,
        authorization: str | None = Header(default=None), db: DbSession = Depends(get_db),
    ) -> dict[str, Any]:
        require_admin(db, authorization)
        q = db.query(AuditLog)
        if login:
            q = q.filter(AuditLog.login == login)
        rows = q.order_by(AuditLog.seq.desc()).limit(max(1, min(limit, 1000))).all()
        ok, broken = verify_chain(db)
        return {"chain_ok": ok, "chain_broken_at": broken, "events": [to_public(r) for r in rows]}

    @app.get("/admin/sessions")
    def admin_sessions(authorization: str | None = Header(default=None), db: DbSession = Depends(get_db)) -> dict[str, Any]:
        require_admin(db, authorization)
        out = []
        for s, login_ in repo.list_sessions(db):
            out.append({
                "login": login_, "state": s.state, "state_reason": s.state_reason,
                "issued_at": aware(s.issued_at).isoformat(), "expires_at": aware(s.expires_at).isoformat(),
                "last_verified_at": aware(s.last_verified_at).isoformat(), "risk": round(s.risk, 4),
                "station": s.station, "ip_segment": s.ip_segment,
            })
        return {"sessions": out}

    # ---------------------------------------------------------------- UI

    def page(name: str):
        def handler(request: Request) -> HTMLResponse:
            return templates.TemplateResponse(request, name, {
                "demo_mode": settings.demo_mode,
                "scenarios": list(DEMO_SCENARIOS),
                "cad_url": _cad_url(),
                "verify_interval": params.session.verify_interval_seconds,
                "enroll_frames": params.enroll.frames_max,
                "login_frames": params.login.frames_max,
            })
        return handler

    app.get("/", response_class=HTMLResponse)(page("index.html"))
    app.get("/ui/enroll", response_class=HTMLResponse)(page("enroll.html"))
    app.get("/ui/login", response_class=HTMLResponse)(page("login.html"))
    app.get("/ui/admin", response_class=HTMLResponse)(page("admin.html"))

    return app


def _cad_url() -> str:
    import os

    return os.environ.get("CAD_PUBLIC_URL", "http://localhost:8100")
