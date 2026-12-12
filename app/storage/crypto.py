"""Криптография хранилища.

* Пароли: argon2id с солью (argon2-cffi, параметры RFC 9106 low-memory profile).
* Биометрические шаблоны: AES-256-GCM на уровне приложения. Ключ приходит из
  переменной окружения и в БД не хранится. В AAD входят идентификатор
  пользователя и версия модели: шаблон нельзя незаметно переставить другому
  пользователю или выдать за шаблон другой версии модели.
"""

from __future__ import annotations

import os

import numpy as np
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from argon2.profiles import RFC_9106_LOW_MEMORY
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app.decision.similarity import EMBEDDING_DIM

_hasher = PasswordHasher.from_parameters(RFC_9106_LOW_MEMORY)

# Хэш-заглушка для выравнивания времени ответа при несуществующем логине.
DUMMY_HASH = _hasher.hash("timing-equalizer-not-a-password")


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(stored_hash: str, password: str) -> bool:
    try:
        return _hasher.verify(stored_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


class TemplateDecryptionError(Exception):
    pass


class TemplateCipher:
    NONCE_LEN = 12

    def __init__(self, key: bytes, key_id: str) -> None:
        if len(key) != 32:
            raise ValueError("AES-256 key must be 32 bytes")
        self._aead = AESGCM(key)
        self.key_id = key_id

    @staticmethod
    def _aad(user_id: int, model_version: str) -> bytes:
        return f"template:v1:{user_id}:{model_version}".encode()

    def encrypt(self, embedding: np.ndarray, user_id: int, model_version: str) -> bytes:
        vec = np.asarray(embedding, dtype="<f4")
        if vec.shape != (EMBEDDING_DIM,):
            raise ValueError(f"embedding must have shape ({EMBEDDING_DIM},)")
        nonce = os.urandom(self.NONCE_LEN)
        return nonce + self._aead.encrypt(nonce, vec.tobytes(), self._aad(user_id, model_version))

    def decrypt(self, blob: bytes, user_id: int, model_version: str) -> np.ndarray:
        if len(blob) <= self.NONCE_LEN:
            raise TemplateDecryptionError("ciphertext too short")
        nonce, ct = blob[: self.NONCE_LEN], blob[self.NONCE_LEN :]
        try:
            raw = self._aead.decrypt(nonce, ct, self._aad(user_id, model_version))
        except InvalidTag as exc:
            raise TemplateDecryptionError("template authentication failed") from exc
        return np.frombuffer(raw, dtype="<f4").copy()
