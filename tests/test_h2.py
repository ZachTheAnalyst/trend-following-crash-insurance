"""Unit tests for H2 (Ledoit-Wolf 2008 Sharpe tests)."""

import numpy as np

from src.h2 import moments, sharpe_diff, sharpe_grad


def _v(mu_i, sd_i, mu_n, sd_n):
    # mean of squares = variance + mean squared 
    return np.array([mu_i, mu_n, sd_i ** 2 + mu_i ** 2, sd_n ** 2 + mu_n ** 2])


def test_sharpe_diff_matches_your_hand_check():
    """Paper hand-check: 0.595 - 0.529  = 0.066 per year."""
    v = _v(0.0003, 0.008, 0.0004, 0.012)
    annual = sharpe_diff(v) * np.sqrt(252)
    assert abs(annual - (0.0003 / 0.008 - 0.0004 / 0.012) * np. sqrt(252)) < 1e-12
    assert abs(annual - 0.0661) < 0.0005


def test_moments_on_a_tiny_series():
    v = moments ([1.0, 3.0], [2.0, 2.0])
    assert np.allclose(v, [2.0, 2.0, 5.0, 4.0])


def test_gradient_matches_finite_differences():
    v = _v(0.0003, 0.008, 0.0004, 0.012)
    g = sharpe_grad(v)
    for k in range(4):
        h = 1e-9 * max(abs(v[k]), 1e-6)
        up, dn = v.copy(), v.copy()
        up[k] += h
        dn[k] -=h
        numeric = (sharpe_diff(up) - sharpe_diff(dn)) / (2 * h)
        assert abs(g[k] - numeric) < 1e-4 * max(1.0, abs(g[k]))