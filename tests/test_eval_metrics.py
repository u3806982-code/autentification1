import numpy as np
import pytest

from eval.metrics import eer, far_at, frr_at, min_pairs_for_far, tau_for_far


def test_tau_for_far_exact():
    imp = np.linspace(0, 1, 100_001)
    tau = tau_for_far(imp, 1e-3)
    assert far_at(imp, tau) <= 1e-3
    assert far_at(imp, np.nextafter(tau, -np.inf) - 1e-6) > 1e-3 - 1e-5


def test_tau_for_far_is_minimal():
    rng = np.random.default_rng(0)
    imp = rng.normal(0, 0.1, 200_000)
    tau = tau_for_far(imp, 1e-4)
    assert far_at(imp, tau) <= 1e-4
    eps_below = np.sort(imp)[::-1][int(1e-4 * imp.size)]
    assert far_at(imp, eps_below) > 1e-4


def test_eer_separable():
    g = np.full(1000, 0.9); i = np.full(1000, 0.1)
    e, _ = eer(g, i)
    assert e == pytest.approx(0.0, abs=1e-3)
    assert frr_at(g, 0.5) == 0 and far_at(i, 0.5) == 0


def test_rule_of_three():
    assert 290_000 < min_pairs_for_far(1e-5) < 310_000
