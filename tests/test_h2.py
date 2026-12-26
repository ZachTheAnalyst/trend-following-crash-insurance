"""Unit tests for H2 (Ledoit-Wolf 2008 Sharpe tests)."""

import numpy as np


from src.h2 import hac_prewhitened_qs, moments, qs_kernel, se_sharpe_diff, sharpe_diff, sharpe_grad, block_sum, boot_stats, lw_test, choose_block_length, coverage, fit_calibration_model, simulate_path, parzen_kernel, se_sharpe_diff_parzen


from src.h2_size import _one, size_model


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


def _model(om, al, be, phi=0.0, n=50_000, seed=0):
    rng = np.random.default_rng(seed)
    return{"c": np.array([0.0003, 0.0002]), "Phi": phi * np.eye(2),
           "garch": np.array([[om, al, be], [om, al, be]]),
           "z": rng.standard_normal((n, 2)), "x0": np.zeros(2)}


def test_fit_recovers_known_garch():
    """Simulate from known parameters, fit, and get them back."""
    true = _model(1e-6, 0.08, 0.90, phi=0.05)
    x = simulate_path(true, 26_000, np.random.default_rng(1))
    est = fit_calibration_model(x)
    assert np.allclose(est["garch"][:, 1], 0.08, atol=0.02)
    assert np.allclose(est["garch"][:, 2], 0.90, atol=0.03)
    assert np.allclose(np.diag(est["Phi"]), 0.05, atol=0.03)


def test_no_garch_no_var_is_plain_resampling():
    """alpha = beta = 0 and no VAR: returns are just the mean plus shocks of size sqrt(omega)."""
    m = _model(1e-4, 0.0, 0.0)
    x = simulate_path(m, 50_000, np.random.default_rng(2))
    assert np.allclose(x.mean(axis=0), m["c"], atol=3e-4)
    assert np.allclose(x.std(axis=0), 0.01, rtol=0.02)


def test_choose_block_length_picks_closest_to_95():
    assert choose_block_length([1, 2, 5], [0.90, 0.94, 0.97]) == 2 
    assert choose_block_length([1, 2, 5], [0.93, 0.97, 0.99]) == 1 # tie: smaller b


def test_coverage_is_reproducible_and_same_in_parallel():
    m = _model(1e-6, 0.05, 0.90)
    a = coverage(m, 500, 0.0, [1, 5], K=6, M=19, seed=7, n_jobs=1)
    b = coverage(m, 500, 0.0, [1, 5], K=6, M=19, seed=7, n_jobs=2)
    assert np.array_equal(a, b)
    assert a.shape == (2,) and np.all((0 <= a) & (a <= 1))


def test_size_model_has_equal_sharpes_and_correlated_shocks():
    m = size_model()
    assert np.allclose(m["garch"][0], m["garch"][1])
    assert np.allclose(m["c"][0], m["c"][1])
    assert abs(np.corrcoef(m["z"].T)[0, 1] - 0.9) < 0.01


def test_size_one_dataset_returns_one_answer_per_block_length():
    m = size_model(n=2_000)
    out = _one((m, 400, [1, 5], 19, np.random.SeedSequence(1), 0.6))
    assert len(out) == 2 and all(isinstance(x, (bool, np.bool_)) for x in out)


def test_parzen_kernel_values():
    assert np.allclose(parzen_kernel([0.0, 0.25, 0.5, 0.75, 1.0, 1.5]),
                       [1.0, 0.71875, 0.25, 0.03125, 0.0, 0.0])


def test_parzen_and_qs_agree_on_independent_data():
    rng = np.random.default_rng(0)
    r = rng.normal(0.05, 1.0, (50_000, 2))
    ratio = se_sharpe_diff_parzen(r[:, 0], r[:, 1]) / se_sharpe_diff(r[:, 0], r[:, 1])
    assert abs(ratio - 1) < 0.02