"""Имитатор клиента САПР.

Демонстрирует интерфейсный контракт, не привязываясь к конкретной САПР:
  * САПР получает от рабочей станции непрозрачный токен сессии;
  * САПР (её серверная часть) периодически вызывает POST /introspect сервиса
    аутентификации, предъявляя свой клиентский секрет;
  * active=true  -> рабочее окно доступно;
    active=false -> окно блокируется (отзыв, истечение, провал перепроверки,
    пользователь отошёл). Причина в САПР не передаётся.
САПР не видит пароль, кадры и биометрию и не имеет доступа к БД сервиса.
"""

from __future__ import annotations

import os
import secrets
import threading
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

AUTH_URL = os.environ.get("AUTH_INTERNAL_URL", "http://localhost:8000")
CLIENT_SECRET = os.environ.get("CAD_CLIENT_SECRET", "")
STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Имитатор клиента САПР")
_lock = threading.Lock()
_bindings: dict[str, tuple[str, float]] = {}   # handle -> (token, created)
MAX_BINDINGS = 1000


class AttachIn(BaseModel):
    token: str = Field(min_length=10, max_length=128)


class StatusIn(BaseModel):
    handle: str = Field(max_length=64)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.post("/api/attach")
def attach(body: AttachIn) -> dict:
    handle = secrets.token_urlsafe(16)
    with _lock:
        if len(_bindings) >= MAX_BINDINGS:
            oldest = min(_bindings, key=lambda h: _bindings[h][1])
            _bindings.pop(oldest)
        _bindings[handle] = (body.token, time.time())
    return {"handle": handle}


@app.post("/api/status")
def status(body: StatusIn) -> dict:
    with _lock:
        item = _bindings.get(body.handle)
    if item is None:
        raise HTTPException(status_code=404, detail="unknown handle")
    try:
        r = httpx.post(
            f"{AUTH_URL}/introspect",
            json={"token": item[0]},
            headers={"X-Client-Secret": CLIENT_SECRET},
            timeout=5.0,
        )
        r.raise_for_status()
        data = r.json()
    except (httpx.HTTPError, ValueError):
        # Сервис аутентификации недоступен -> доступ закрыт (fail-closed).
        return {"active": False, "error": "auth_unavailable"}
    return {"active": bool(data.get("active")), "sub": data.get("sub"), "exp": data.get("exp"),
            "checked_at": int(time.time())}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
