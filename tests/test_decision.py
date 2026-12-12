"""Юнит-тесты решающего правила, риска и порога (без БД и нейросети)."""

from __future__ import annotations

import numpy as np
import pytest

from app.config import load_params
from app.decision.policy import Reason, decide
from app.decision.risk import (
    ContextObservation, HistoryEntry, RiskWeightsT, in_allowed_networks, ip_segment,
    login_risk, r_ip, r_time, session_risk,
)
from app.decision.similarity import build_template, l2_normalize, similarity
from app.decision.threshold import adaptive_threshold

W = RiskWeightsT(0.4, 0.2, 0.4)


def test_params_file_matches_documented_defaults():
    p = load_params()
    assert (p.risk.weights.ip, p.risk.weights.time, p.risk.weights.behavior) == (0.4, 0.2, 0.4)
    assert p.decision.tau_max == 0.95
    assert p.enroll.frames_min == 5 and p.enroll.frames_max == 10
    assert p.login.frames_min == 3 and p.login.frames_max == 5


# ---------------- порог

def test_threshold_equals_tau0_at_zero_risk():
    assert adaptive_threshold(0.4, 0.0, 0.2, 0.95) == pytest.approx(0.4)


def test_threshold_monotonic():
    taus = [adaptive_threshold(0.4, r, 0.2, 0.95) for r in np.linspace(0, 1, 21)]
    assert all(b >= a for a, b in zip(taus, taus[1:]))


def test_threshold_cap():
    assert adaptive_threshold(0.9, 1.0, 0.5, 0.95) == pytest.approx(0.95)


@pytest.mark.parametrize("bad", [-0.01, 1.01])
def test_threshold_rejects_out_of_range_risk(bad):
    with pytest.raises(ValueError):
        adaptive_threshold(0.4, bad, 0.2, 0.95)


# ---------------- решение

def test_decide_boundaries():
    # ровно на пороге — допуск (s >= tau, s_live >= s_min)
    d = decide(0.5, 0.5, tau0=0.4, risk=0.5, k=0.2, s_min=0.5, tau_max=0.95)
    assert d.ok and d.tau == pytest.approx(0.5) and d.reasons == (Reason.OK,)
    d = decide(0.4999, 0.9, 0.4, 0.5, 0.2, 0.5, 0.95)
    assert not d.ok and d.reasons == (Reason.SIMILARITY_LOW,)
    d = decide(0.9, 0.4999, 0.4, 0.5, 0.2, 0.5, 0.95)
    assert not d.ok and d.reasons == (Reason.LIVENESS_LOW,)
    d = decide(0.1, 0.1, 0.4, 0.5, 0.2, 0.5, 0.95)
    assert set(d.reasons) == {Reason.LIVENESS_LOW, Reason.SIMILARITY_LOW}


def test_same_similarity_denied_under_risk():
    s = 0.45
    assert decide(s, 0.9, 0.4, 0.0, 0.2, 0.5, 0.95).ok
    assert not decide(s, 0.9, 0.4, 1.0, 0.2, 0.5, 0.95).ok


# ---------------- сходство и шаблон

def test_similarity_requires_normalized():
    with pytest.raises(ValueError):
        similarity(np.ones(512), np.ones(512))


def test_template_is_normalized_mean():
    rng = np.random.default_rng(0)
    base = l2_normalize(rng.standard_normal(512))
    embs = [l2_normalize(base + 0.1 * rng.standard_normal(512)) for _ in range(6)]
    e_ref, mean_s, var_s = build_template(embs)
    assert np.linalg.norm(e_ref) == pytest.approx(1.0, abs=1e-5)
    assert similarity(e_ref, base) > max(similarity(e, base) for e in embs) - 1e-6
    assert 0 < mean_s <= 1 and var_s >= 0


# ---------------- риск

def H(seg="10.1.1.0/24", st="ws-01", hour=10, wd=1, ok=True):
    return HistoryEntry(seg, st, hour, wd, ok)


def test_ip_segment_and_networks():
    assert ip_segment("10.1.1.77", 24) == "10.1.1.0/24"
    assert in_allowed_networks("192.168.5.5", ["192.168.0.0/16"])
    assert not in_allowed_networks("203.0.113.5", ["192.168.0.0/16", "10.0.0.0/8"])
    assert not in_allowed_networks("garbage", ["0.0.0.0/0"])


def test_r_ip_levels():
    hist = [H()]
    assert r_ip(ContextObservation("10.1.1.9", "ws-01", 10, 1), hist, 24) == 0.0
    assert r_ip(ContextObservation("10.1.2.9", "ws-01", 10, 1), hist, 24) == 0.5
    assert r_ip(ContextObservation("10.1.2.9", "ws-99", 10, 1), hist, 24) == 1.0
    # неуспешные входы не делают сегмент известным
    assert r_ip(ContextObservation("10.1.1.9", "ws-01", 10, 1), [H(ok=False)], 24) == 1.0


def test_r_time():
    assert r_time(2, (8, 20), [], cold_start=True) == 1.0
    assert r_time(10, (8, 20), [], cold_start=True) == 0.0
    hist = [H(hour=9)] * 6
    assert r_time(10, (8, 20), hist, cold_start=False) == 0.0
    assert r_time(17, (8, 20), hist, cold_start=False) == 0.5


def _risk(obs, hist, fails=0):
    return login_risk(obs, hist, fails, weights=W, work_hours=(8, 20), cold_start_n=5,
                      lockout_threshold=5, ip_prefix=24)


def test_cold_start_disables_anomaly():
    rb = _risk(ContextObservation("10.1.1.9", "ws-01", 10, 1), [H()] * 4)
    assert rb.cold_start and rb.r_anom is None and rb.r == 0.0
    rb = _risk(ContextObservation("10.1.1.9", "ws-01", 10, 1), [H()] * 4, fails=5)
    assert rb.r_beh == 1.0 and rb.r == pytest.approx(0.4)


def test_risk_after_cold_start_uses_isolation_forest():
    hist = [H(hour=h % 3 + 9, wd=h % 5) for h in range(30)]
    normal = _risk(ContextObservation("10.1.1.9", "ws-01", 10, 2), hist)
    night = _risk(ContextObservation("10.1.1.9", "ws-01", 3, 6), hist)
    assert not normal.cold_start and normal.r_anom is not None
    assert night.r_anom > normal.r_anom
    assert night.r > normal.r


def test_risk_bounds_and_worst_case():
    rb = _risk(ContextObservation("172.20.0.1", "new", 3, 6), [], fails=10)
    assert rb.r == pytest.approx(1.0)
    assert 0.0 <= rb.r <= 1.0


def test_session_risk_grows_with_time_since_verify():
    obs = ContextObservation("10.1.1.9", "ws-01", 10, 1)
    kw = dict(weights=W, work_hours=(8, 20), t_max_seconds=600, ip_prefix=24)
    r0 = session_risk(obs, "10.1.1.0/24", "ws-01", 0, **kw)
    r1 = session_risk(obs, "10.1.1.0/24", "ws-01", 300, **kw)
    r2 = session_risk(obs, "10.1.1.0/24", "ws-01", 6000, **kw)
    assert r0.r == 0.0 and r1.r == pytest.approx(0.2) and r2.r == pytest.approx(0.4)
    moved = session_risk(ContextObservation("10.9.9.9", "ws-01", 10, 1), "10.1.1.0/24", "ws-01", 0, **kw)
    assert moved.r_ip == 0.5
