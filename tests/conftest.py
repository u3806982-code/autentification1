from __future__ import annotations

import base64
import os

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, load_params
from app.face.fake import FakeFaceEngine
from app.main import create_app

KEY = os.urandom(32)
CAD_SECRET = "test-cad-secret"


def make_settings(tmp_path, **over) -> Settings:
    base = dict(
        database_url=f"sqlite:///{tmp_path}/auth.db",
        template_key=KEY,
        cad_client_secret=CAD_SECRET,
        demo_mode=True,
        bootstrap_admin_login="admin",
        face_engine="fake",
    )
    base.update(over)
    return Settings(**base)


@pytest.fixture
def params():
    return load_params()


@pytest.fixture
def make_client(tmp_path, params):
    def _make(**over) -> TestClient:
        settings = make_settings(tmp_path, **over)
        app = create_app(params, settings, FakeFaceEngine(params.model.version))
        return TestClient(app, client=("127.0.0.1", 50000))
    return _make


@pytest.fixture
def client(make_client) -> TestClient:
    return make_client()
