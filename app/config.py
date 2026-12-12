"""Загрузка параметров решающего правила (params.yaml) и настроек окружения.

Параметры алгоритма (пороги, веса) живут только в params.yaml, секреты и
режимы развёртывания — только в переменных окружения. Код не содержит
"магических" чисел решающего правила.
"""

from __future__ import annotations

import base64
import os
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PARAMS = ROOT / "config" / "params.yaml"


class ModelParams(BaseModel):
    name: str
    version: str
    det_size: int = 640


class DecisionParams(BaseModel):
    tau0: float = Field(ge=-1.0, le=1.0)
    k: float = Field(ge=0.0)
    tau_max: float = Field(ge=-1.0, le=1.0)
    s_min: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check(self) -> "DecisionParams":
        if self.tau_max < self.tau0:
            raise ValueError("tau_max must be >= tau0")
        return self


class RiskWeights(BaseModel):
    ip: float = Field(ge=0.0)
    time: float = Field(ge=0.0)
    behavior: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _sum_to_one(self) -> "RiskWeights":
        total = self.ip + self.time + self.behavior
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"risk weights must sum to 1, got {total}")
        return self


class RiskParams(BaseModel):
    weights: RiskWeights
    cold_start_n: int = Field(ge=0)
    work_hours: tuple[int, int]
    timezone: str = "UTC"
    allowed_networks: list[str]
    ip_segment_prefix: int = Field(ge=8, le=32)
    failure_window_hours: int = Field(ge=1)

    @field_validator("work_hours")
    @classmethod
    def _hours(cls, v: tuple[int, int]) -> tuple[int, int]:
        start, end = v
        if not (0 <= start < end <= 24):
            raise ValueError("work_hours must satisfy 0 <= start < end <= 24")
        return v


class FramesParams(BaseModel):
    frames_min: int = Field(ge=1)
    frames_max: int = Field(ge=1)
    min_motion: float = 0.0
    embed_frames: int = Field(default=2, ge=1)


class QualityParams(BaseModel):
    det_score_min: float
    face_size_min_px: int
    sharpness_min: float
    brightness_min: float
    brightness_max: float
    yaw_max: float
    pitch_min: float
    pitch_max: float


class SessionParams(BaseModel):
    ttl_seconds: int = Field(gt=0)
    verify_interval_seconds: int = Field(gt=0)
    verify_grace_factor: float = Field(ge=1.0)
    t_max_seconds: int = Field(gt=0)


class SecurityParams(BaseModel):
    nonce_ttl_seconds: int = Field(gt=0)
    lockout_threshold: int = Field(ge=1)
    lockout_base_seconds: float = Field(gt=0)
    lockout_max_seconds: float = Field(gt=0)
    password_min_length: int = Field(ge=1)
    max_frame_bytes: int = Field(gt=0)


class Params(BaseModel):
    model: ModelParams
    decision: DecisionParams
    risk: RiskParams
    enroll: FramesParams
    login: FramesParams
    quality: QualityParams
    session: SessionParams
    security: SecurityParams


def load_params(path: str | os.PathLike | None = None) -> Params:
    p = Path(path) if path else Path(os.environ.get("PARAMS_FILE", DEFAULT_PARAMS))
    with p.open("r", encoding="utf-8") as fh:
        return Params.model_validate(yaml.safe_load(fh))


class Settings(BaseModel):
    """Настройки развёртывания. Секреты не имеют значений по умолчанию,
    кроме явно помеченного demo-режима."""

    database_url: str
    template_key: bytes          # 32 байта, AES-256-GCM
    template_key_id: str = "k1"
    cad_client_secret: str
    demo_mode: bool = False
    bootstrap_admin_login: str | None = None
    face_engine: str = "insightface"   # insightface | fake (только тесты)
    liveness_mode: str = "model"       # model | stub
    liveness_stub_value: float = 1.0
    biometric_workers: int = 2           # одновременно обрабатываемых серий кадров
    model_root: str = "~/.insightface"
    trust_proxy_headers: bool = False

    @field_validator("template_key")
    @classmethod
    def _key_len(cls, v: bytes) -> bytes:
        if len(v) != 32:
            raise ValueError("TEMPLATE_KEY must decode to exactly 32 bytes")
        return v


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_settings() -> Settings:
    key_b64 = os.environ.get("TEMPLATE_KEY")
    if not key_b64:
        raise RuntimeError("TEMPLATE_KEY is not set (base64 of 32 random bytes)")
    secret = os.environ.get("CAD_CLIENT_SECRET")
    if not secret:
        raise RuntimeError("CAD_CLIENT_SECRET is not set")
    return Settings(
        database_url=os.environ.get("DATABASE_URL", "sqlite:///./auth.db"),
        template_key=base64.b64decode(key_b64),
        template_key_id=os.environ.get("TEMPLATE_KEY_ID", "k1"),
        cad_client_secret=secret,
        demo_mode=_env_bool("DEMO_MODE"),
        bootstrap_admin_login=os.environ.get("BOOTSTRAP_ADMIN_LOGIN") or None,
        face_engine=os.environ.get("FACE_ENGINE", "insightface"),
        liveness_mode=os.environ.get("LIVENESS_MODE", "model"),
        liveness_stub_value=float(os.environ.get("LIVENESS_STUB_VALUE", "1.0")),
        biometric_workers=int(os.environ.get("BIOMETRIC_WORKERS", "2")),
        model_root=os.environ.get("MODEL_ROOT", "~/.insightface"),
        trust_proxy_headers=_env_bool("TRUST_PROXY_HEADERS"),
    )


@lru_cache(maxsize=1)
def get_params() -> Params:
    return load_params()
