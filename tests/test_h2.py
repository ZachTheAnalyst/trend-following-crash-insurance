"""Unit tests for H2 (Ledoit-Wolf 2008 Sharpe tests)."""

import numpy as np


from src.h2 import hac_prewhitened_qs, moments, qs_kernel, se_sharpe_diff, sharpe_diff, sharpe_grad, block_sum, boot_stats, lw_test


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


def test_qs_kernel_values():
    assert qs_kernel([0.0])[0] == 1.0
    assert abs(qs_kernel([1.0])[0] - 0.137861) < 1e-5
    assert np.allclose(qs_kernel([0.7]), qs_kernel([-0.7]))


def test_hac_on_independent_data_is_the_covariance():
    rng = np.random.default_rng(0)
    p = hac_prewhitened_qs(rng.normal(size=(100_000, 2)))
    assert np.allclose(p, np.eye(2), atol=0.03)


def test_hac_on_ar1_matches_the_known_long_run_variance():
    """AR(1) with rho = 0.5 and unit shocks: long-run variance = 1 / (1 - 0.5)^2 = 4."""
    rng = np.random.default_rng(1)
    e = rng.normal(size=200_000)
    y = np.zeros_like(e)
    for t in range(1, len(e)):
        y[t] = 0.5 * y[t - 1] + e[t]
    P = hac_prewhitened_qs((y - y.mean())[:, None])
    assert abs(P[0, 0] - 4.0) < 0.12


def test_se_matches_the_iid_normal_formula():
    """Independent normal returns: Var(Delta-hat) = (2 + 0.5 * (SR_i^2 + SR_n^2)) / T
    (Memmel 2003 with zero correlation). HAC must agree when that formula is valid."""
    rng = np.random.default_rng(0)
    T = 100_000
    ri = rng.normal(0.05, 1.0, T)
    rn = rng.normal(0.05, 1.0, T)
    expected = np.sqrt((2 + 0.5 * (0.05 ** 2 + 0.05 ** 2)) / T)
    assert abs(se_sharpe_diff(ri, rn) / expected -1) < 0.03


def test_block_sums_wrap_around():
    """Blocks of 2 from [1, 2, 3, 4]: 1+2, 2+3, 3+4, 4+1 (wraps)."""
    z = np.array([[1.0], [2.0], [3.0], [4.0]])
    assert block_sum(z, 2).ravel().tolist() == [3.0, 5.0, 7.0, 5.0]


def test_b1_bootstrap_se_is_the_iid_formula():
    """Paper footnote 9: with b = 1, Psi * is the sample covariance of the data."""
    rng = np.random.default_rng(0)
    r = rng.normal(size=(300, 2))
    z = np.column_stack([r[:, 0], r[:, 1], r[:, 0] ** 2, r[:, 1] ** 2])
    d, s = boot_stats(block_sum(z, 1), np.arange(300)[None, :], 1)
    v = moments(r[:, 0], r[:, 1])
    g = sharpe_grad(v)
    C = np.cov(z.T, bias=True)
    assert np.isclose(d[0], sharpe_diff(v))
    assert np.isclose(s[0], np.sqrt(g @ C @ g / 300))


def test_clear_difference_is_detected_and_ci_is_symmetric():
    rng = np.random.default_rng(1)
    ri = rng.normal(0.15, 1.0, 5000)
    rn = rng.normal(0.0, 1.0, 5000)
    out = lw_test(ri, rn, b=5, M=499, rng=rng)
    lo, hi = out["ci"]
    assert out["p"] < 0.01
    assert lo > 0
    assert np.isclose(out["delta"] - lo, hi - out["delta"])


def test_size_is_close_to_5_percent_when_sharpes_are_equal():
    """200 datasets with truly equal sharpes: the test should reject about 5% of the time."""
    rng = np.random.default_rng(2)
    rejections = 0
    for _ in range(200):
        r = rng.normal(0.05, 1.0, (2000, 2))
        rejections += lw_test(r[:, 0], r[:, 1], b=1, M=199, rng=rng)["p"] < 0.05
    assert 0.02 <= rejections / 200 <= 0.09