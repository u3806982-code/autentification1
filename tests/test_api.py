"""Сквозные тесты API на детерминированном движке (без нейросети)."""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import select, update

from app.storage.models import AuditLog, Session as SessionRow, Template, User
from tests.conftest import CAD_SECRET
from tests.helpers import PASSWORD, enroll, login, nonce, verify
from tests.synth import series_b64


def db_of(c):
    from app.storage.db import make_engine, make_session_factory
    return make_session_factory(make_engine(c.app.state.settings.database_url))()


def introspect(c, token, secret=CAD_SECRET):
    return c.post("/introspect", json={"token": token}, headers={"X-Client-Secret": secret})


# ---------------- регистрация

def test_enroll_and_login_success(client):
    r = enroll(client)
    assert r.status_code == 200, r.text
    r = login(client)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ok" and body["token"]
    assert body["debug"]["s"] > 0.99 and body["debug"]["tau"] == pytest.approx(0.4)


def test_enroll_stores_encrypted_template_only(client):
    enroll(client)
    db = db_of(client)
    tpl = db.execute(select(Template)).scalar_one()
    assert tpl.model_version == client.app.state.params.model.version
    assert len(tpl.ciphertext) == 12 + 512 * 4 + 16  # nonce + float32[512] + GCM tag
    assert tpl.frames_used >= 5


def test_no_frames_persisted(client, tmp_path):
    enroll(client); login(client)
    db = db_of(client)
    sample = series_b64(7, 1)[0][:40]
    for row in db.execute(select(AuditLog)).scalars():
        assert sample not in (row.details or "")
    assert not list(tmp_path.glob("*.jpg")) and not list(tmp_path.glob("*.png"))


def test_enroll_rejects_duplicate_and_bad_input(client):
    assert enroll(client).status_code == 200
    assert enroll(client).status_code == 400
    assert enroll(client, login="x").status_code == 400                    # короткий логин
    assert enroll(client, login="petrov", password="short").status_code == 400
    assert enroll(client, login="petrov", n=3).status_code == 400          # мало кадров


def test_enroll_requires_liveness(client):
    r = enroll(client, login="spoof", live=0.1)
    assert r.status_code == 400 and r.json()["debug"]["reason"] == "LIVENESS_LOW"


# ---------------- вход: отказы

def test_uniform_denial(client):
    enroll(client)
    bodies = [
        login(client, password="wrong-password").json(),
        login(client, identity=99).json(),           # чужое лицо
        login(client, live=0.1).json(),              # фото
        login(client, login="nobody").json(),        # нет такого логина
    ]
    for b in bodies:
        assert b["status"] == "denied" and b["message"] == "Доступ отклонён"
        assert set(b) <= {"status", "message", "debug", "hints"}
    reasons = [b["debug"]["reason"] for b in bodies]
    assert reasons == ["BAD_CREDENTIALS", "SIMILARITY_LOW", "LIVENESS_LOW", "BAD_CREDENTIALS"]


def test_no_debug_outside_demo_mode(make_client):
    c = make_client(demo_mode=False)
    enroll(c)
    r = login(c, password="bad-password-1")
    assert "debug" not in r.json()
    r = login(c)
    assert "debug" not in r.json()


def test_demo_scenarios_ignored_outside_demo_mode(make_client):
    c = make_client(demo_mode=False)
    enroll(c, scenario="foreign_segment")    # сценарий игнорируется -> 127.0.0.1 допустим
    assert login(c, scenario="foreign_segment").status_code == 200


def test_password_checked_before_biometrics(client, monkeypatch):
    enroll(client)
    calls = {"n": 0}
    eng = client.app.state.service.engine
    orig = eng.detect

    def counting(img):
        calls["n"] += 1
        return orig(img)

    monkeypatch.setattr(eng, "detect", counting)
    login(client, password="wrong-password")
    assert calls["n"] == 0
    login(client)
    assert calls["n"] > 0


def test_lockout_backoff(client):
    enroll(client)
    for _ in range(5):
        assert login(client, password="wrong-password").json()["debug"]["reason"] == "BAD_CREDENTIALS"
    r = login(client)  # верный пароль, но учётная запись заблокирована
    assert r.status_code == 401 and r.json()["debug"]["reason"] == "LOCKED"
    db = db_of(client)
    u = db.execute(select(User)).scalar_one()
    assert u.failed_attempts == 5 and u.locked_until is not None
    # снимаем блокировку по времени и проверяем, что задержка растёт
    db.execute(update(User).values(locked_until=None)); db.commit()
    login(client, password="wrong-password")
    db.expire_all()
    u = db.execute(select(User)).scalar_one()
    from app.timeutil import aware, utcnow
    assert aware(u.locked_until) - utcnow() > timedelta(seconds=1.5)


def test_quality_failure_not_counted(client):
    enroll(client)
    r = login(client, identity=0)            # лицо не найдено (FTA)
    assert r.json()["debug"]["reason"] == "NO_FACE" and r.json()["hints"]
    db = db_of(client)
    assert db.execute(select(User)).scalar_one().failed_attempts == 0


def test_multiple_faces_rejected(client):
    enroll(client)
    assert login(client, faces=2).json()["debug"]["reason"] == "MULTIPLE_FACES"


def test_static_series_rejected(client):
    enroll(client)
    r = login(client, static=True)
    assert r.status_code == 401 and r.json()["debug"]["reason"] == "STATIC_SERIES"


def test_replay_rejected(client):
    enroll(client)
    n = nonce(client)
    assert login(client, nonce_value=n).status_code == 200
    r = login(client, nonce_value=n)
    assert r.status_code == 401 and r.json()["debug"]["reason"] == "NONCE_INVALID"


def test_expired_nonce_rejected(client):
    from app.storage.models import Nonce
    enroll(client)
    n = nonce(client)
    db = db_of(client)
    from app.timeutil import utcnow
    db.execute(update(Nonce).where(Nonce.value == n).values(expires_at=utcnow() - timedelta(seconds=1))); db.commit()
    assert login(client, nonce_value=n).json()["debug"]["reason"] == "NONCE_INVALID"


def test_foreign_segment_hard_deny(client):
    enroll(client)
    r = login(client, scenario="foreign_segment")
    assert r.json()["debug"]["reason"] == "CONTEXT_DENIED"


def test_adaptive_threshold_denies_borderline_in_risky_context(client):
    enroll(client)
    # шум даёт s между tau0 и tau(r=1)
    ok = login(client, noise=87)
    d = ok.json()["debug"]
    assert ok.status_code == 200, d
    risky = login(client, noise=87, scenario="new_station_night")
    d2 = risky.json()["debug"]
    assert d2["risk"]["r"] > d["risk"]["r"]
    assert d2["tau"] > d["tau"]
    assert risky.status_code == 401 and d2["reason"] == "SIMILARITY_LOW", (d, d2)


def test_model_version_mismatch(client):
    enroll(client)
    db = db_of(client)
    db.execute(update(Template).values(model_version="old-model")); db.commit()
    assert login(client).json()["debug"]["reason"] == "MODEL_VERSION_MISMATCH"


# ---------------- сессия, интроспекция, отзыв

def test_introspect_requires_client_secret(client):
    enroll(client)
    tok = login(client).json()["token"]
    assert introspect(client, tok, secret="wrong").status_code == 401
    assert client.post("/introspect", json={"token": tok}).status_code == 401
    r = introspect(client, tok).json()
    assert r["active"] is True and r["sub"] == "ivanov"


def test_introspect_unknown_token(client):
    assert introspect(client, "nope").json() == {"active": False}


def test_introspect_expired(client):
    enroll(client)
    tok = login(client).json()["token"]
    db = db_of(client)
    from app.timeutil import utcnow
    db.execute(update(SessionRow).values(expires_at=utcnow() - timedelta(seconds=1))); db.commit()
    assert introspect(client, tok).json() == {"active": False}


def test_introspect_missed_verification(client):
    enroll(client)
    tok = login(client).json()["token"]
    db = db_of(client)
    from app.timeutil import utcnow
    db.execute(update(SessionRow).values(last_verified_at=utcnow() - timedelta(hours=1))); db.commit()
    assert introspect(client, tok).json() == {"active": False}


def test_session_verify_ok_then_face_absent_then_back(client):
    enroll(client)
    tok = login(client).json()["token"]
    assert verify(client, tok).json()["state"] == "active"
    r = verify(client, tok, faces=0)
    assert r.json()["state"] == "suspended"
    assert introspect(client, tok).json()["active"] is False
    r = verify(client, tok)
    assert r.json()["state"] == "active"
    assert introspect(client, tok).json()["active"] is True


def test_session_verify_other_person_revokes(client):
    enroll(client)
    tok = login(client).json()["token"]
    r = verify(client, tok, identity=42)
    assert r.json()["state"] == "revoked"
    assert introspect(client, tok).json()["active"] is False
    assert verify(client, tok).json()["state"] == "revoked"   # отзыв необратим


def test_logout_and_admin_revoke(client):
    enroll(client, login="admin", identity=1)
    enroll(client, login="ivanov", identity=7)
    user_tok = login(client).json()["token"]
    admin_tok = login(client, login="admin", identity=1).json()["token"]
    # обычный пользователь не может отозвать чужую сессию
    r = client.post("/session/revoke", json={"login": "admin"}, headers={"Authorization": f"Bearer {user_tok}"})
    assert r.status_code == 403
    r = client.post("/session/revoke", json={"login": "ivanov"}, headers={"Authorization": f"Bearer {admin_tok}"})
    assert r.status_code == 200
    assert introspect(client, user_tok).json()["active"] is False
    r = client.post("/session/revoke", json={}, headers={"Authorization": f"Bearer {admin_tok}"})
    assert r.status_code == 200 and introspect(client, admin_tok).json()["active"] is False


def test_audit_rbac_and_content(client):
    enroll(client, login="admin", identity=1)
    enroll(client)
    user_tok = login(client).json()["token"]
    login(client, password="wrong-password")
    assert client.get("/audit").status_code == 403
    assert client.get("/audit", headers={"Authorization": f"Bearer {user_tok}"}).status_code == 403
    admin_tok = login(client, login="admin", identity=1).json()["token"]
    r = client.get("/audit", headers={"Authorization": f"Bearer {admin_tok}"}).json()
    assert r["chain_ok"] is True
    ev = [e for e in r["events"] if e["event"] == "login" and e["login"] == "ivanov"]
    assert {e["reason"] for e in ev} >= {"OK", "BAD_CREDENTIALS"}
    ok = next(e for e in ev if e["reason"] == "OK")
    assert ok["s"] is not None and ok["s_live"] is not None and ok["tau"] is not None and ok["risk"] is not None


def test_audit_no_vectors(client):
    enroll(client); login(client)
    db = db_of(client)
    for row in db.execute(select(AuditLog)).scalars():
        txt = row.details or ""
        assert "embedding" not in txt and len(txt) < 20000


def test_quality_endpoint(client):
    good = client.post("/quality", json={"frame": series_b64(7, 1)[0]}).json()
    assert good["face_found"] and good["ok"]
    none = client.post("/quality", json={"frame": series_b64(0, 1)[0]}).json()
    assert not none["face_found"]
    dark = client.post("/quality", json={"frame": series_b64(7, 1, brightness=20)[0]}).json()
    assert not dark["ok"] and any("темно" in h for h in dark["hints"])
