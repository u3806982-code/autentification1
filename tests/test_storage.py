"""Хранилище: пароли, шифрование шаблонов, журнал с цепочкой хэшей."""

from __future__ import annotations

import os

import numpy as np
import pytest
from sqlalchemy import update

from app.audit.log import verify_chain, write_event
from app.storage.crypto import TemplateCipher, TemplateDecryptionError, hash_password, verify_password
from app.storage.db import init_db, make_engine, make_session_factory
from app.storage.models import AuditLog


def test_password_hash_is_argon2id_and_salted():
    h1, h2 = hash_password("secret-pass"), hash_password("secret-pass")
    assert h1.startswith("$argon2id$") and h1 != h2
    assert verify_password(h1, "secret-pass")
    assert not verify_password(h1, "Secret-pass")
    assert not verify_password("garbage", "secret-pass")


def _vec(seed=0):
    v = np.random.default_rng(seed).standard_normal(512).astype(np.float32)
    return v / np.linalg.norm(v)


def test_template_roundtrip():
    c = TemplateCipher(os.urandom(32), "k1")
    v = _vec()
    blob = c.encrypt(v, 1, "m1")
    assert v.tobytes() not in blob
    assert np.array_equal(c.decrypt(blob, 1, "m1"), v)


def test_template_no_key_wrong_key():
    blob = TemplateCipher(os.urandom(32), "k1").encrypt(_vec(), 1, "m1")
    with pytest.raises(TemplateDecryptionError):
        TemplateCipher(os.urandom(32), "k1").decrypt(blob, 1, "m1")


def test_template_bound_to_user_and_model_version():
    c = TemplateCipher(os.urandom(32), "k1")
    blob = c.encrypt(_vec(), 1, "m1")
    with pytest.raises(TemplateDecryptionError):
        c.decrypt(blob, 2, "m1")      # чужой пользователь
    with pytest.raises(TemplateDecryptionError):
        c.decrypt(blob, 1, "m2")      # другая версия модели
    tampered = bytearray(blob); tampered[-1] ^= 1
    with pytest.raises(TemplateDecryptionError):
        c.decrypt(bytes(tampered), 1, "m1")


@pytest.fixture
def db(tmp_path):
    eng = make_engine(f"sqlite:///{tmp_path}/a.db")
    init_db(eng)
    s = make_session_factory(eng)()
    yield s
    s.close()


def test_audit_chain_detects_tampering(db):
    for i in range(5):
        write_event(db, event="login", result="deny", reason="BAD_CREDENTIALS", login=f"u{i}", s=0.1 * i)
    db.commit()
    assert verify_chain(db) == (True, None)
    db.execute(update(AuditLog).where(AuditLog.seq == 3).values(result="allow"))
    db.commit()
    ok, broken = verify_chain(db)
    assert not ok and broken == 3


def test_audit_chain_detects_deletion(db):
    for i in range(4):
        write_event(db, event="login", result="deny", reason="X")
    db.commit()
    db.query(AuditLog).filter(AuditLog.seq == 2).delete()
    db.commit()
    assert verify_chain(db)[0] is False


def test_audit_rejects_biometric_payload(db):
    with pytest.raises(ValueError):
        write_event(db, event="login", result="deny", reason="X", details={"embedding": [0.1]})
