"""Мера сходства (глава 3.2): косинус для L2-нормированных векторов."""

from __future__ import annotations

import numpy as np

EMBEDDING_DIM = 512


def l2_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    norm = float(np.linalg.norm(v))
    if not np.isfinite(norm) or norm < eps:
        raise ValueError("cannot normalize a zero or non-finite vector")
    return (v / norm).astype(np.float32)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """s = a^T b. Оба вектора обязаны быть L2-нормированы (проверяется)."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    for name, v in (("a", a), ("b", b)):
        n = float(np.linalg.norm(v))
        if abs(n - 1.0) > 1e-3:
            raise ValueError(f"vector {name} is not L2-normalized (norm={n:.4f})")
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def build_template(embeddings: list[np.ndarray]) -> tuple[np.ndarray, float, float]:
    """Эталон = нормированное среднее L2-нормированных эмбеддингов (3.2.4).

    Возвращает (e_ref, mean_s, var_s): среднее и дисперсию сходства кадров
    с эталоном — разброс, сохраняемый для анализа адаптивного порога.
    """
    if not embeddings:
        raise ValueError("at least one embedding is required")
    stack = np.stack([l2_normalize(e) for e in embeddings])
    e_ref = l2_normalize(stack.mean(axis=0))
    sims = stack @ e_ref
    return e_ref, float(sims.mean()), float(sims.var())
