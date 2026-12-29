"""Unit tests for H3 (factor alphas with Newey-West errors)."""

import numpy as np
import pandas as pd
import pytest


from src.h3 import factor_regression, h3_test, nw_ols
from src.power import nw_t


def _days(n):
    return pd.bdate_range("2000-01-03", periods=n)


def test_constant_only_matches_the_nw_mean_test():
    """With only a constant, the alpha and its se equal nw_t (the mean test used in H1/H2)."""
    d = np.random.default_rng(1).standard_normal(3000) * 0.01 + 0.0002
    beta, se, lag = nw_ols(d, np.ones((3000, 1)))
    mean, se_mean, _ = nw_t(d)
    assert np.isclose(beta[0], mean)
    assert np.isclose(se[0], se_mean)


def test_lag_zero_is_the_white_formula():
    rng = np.random.default_rng(2)
    X = np.column_stack([np.ones(500), rng.standard_normal(500)])
    y = X @ [0.1, 0.5] + rng.standard_normal(500) * (1+np.abs(X[:, 1]))
    beta, se, _ = nw_ols(y, X, lag=0)
    e = y - X @ beta
    A = np.linalg.inv(X.T @ X)
    white = A @ (X.T * e ** 2) @ X @ A
    assert np.allclose(se, np.sqrt(np.diag(white)))


def test_recovers_a_known_alpha_and_loading():
    rng = np.random.default_rng(3)
    n = 20000
    f = pd.DataFrame(rng.standard_normal((n, 2)) * 0.01, index=_days(n), columns=["Mkt-RF", "SMB"])
    y = 0.0004 + 0.6 * f["Mkt-RF"] - 0.2 * f["SMB"] + rng.standard_normal(n) * 0.002
    r = factor_regression(y, f, ["Mkt-RF", "SMB"])
    assert abs(r["alpha_pct_per_year"] - 10.08) < 3 * (r["alpha_ci95"][1] - r["alpha_ci95"][0]) / 3.92
    assert np.isclose(r["loadings"]["Mkt-RF"], 0.6, atol=0.01)
    assert np.isclose(r["loadings"]["SMB"], -0.2, atol=0.01)
    assert r["reading"] == "significant"
    half_width = (r["alpha_ci95"][1] - r["alpha_ci95"][0]) / 2
    assert np.isclose(half_width, 1.96 * r["alpha_pct_per_year"] / r["alpha_t"])


def test_a_factor_on_itself_has_zero_alpha():
    rng = np.random.default_rng(4)
    f = pd.DataFrame({"Mkt-RF": rng.standard_normal(1000) * 0.01}, index =_days(1000))
    r = factor_regression(f["Mkt-RF"], f, ["Mkt-RF"])
    assert abs(r["alpha_pct_per_year"]) < 1e-10
    assert np.isclose(r["loadings"]["Mkt-RF"], 1.0)
    assert np.isclose(r["r2"], 1.0)


def test_missing_factor_day_stops_the_run():
    f = pd.DataFrame({"Mkt-RF": np.zeros(10)}, index=_days(10))
    y = pd.Series(np.zeros(11), index=_days(11))
    with pytest.raises(ValueError, match="factor data missing"):
        factor_regression(y, f, ["Mkt-RF"])


def test_ff5_models_start_in_1963():
    n = 30000
    idx = pd.bdate_range("1940-01-01", periods=n)
    rng = np.random.default_rng(5)
    ff3 = pd.DataFrame(rng.standard_normal((n, 3)) * 0.01, index=idx, columns=["Mkt-RF", "SMB", "HML"])
    ff5 = pd.DataFrame(rng.standard_normal((n, 5)) *0.01, index=idx,
                       columns=["Mkt-RF", "SMB", "HML", "RMW", "CMA"]).loc["1963-07-01":]
    mom = pd.DataFrame({"Mom": rng.standard_normal(n) * 0.01}, index=idx)
    ri = pd.Series(rng.standard_normal(n) * 0.01, index=idx)
    out = h3_test(ri, ri * 1.5, ff3, ff5, mom)
    assert out["ff5_umd"]["strategy"]["first_day"] == "1963-07-01"
    assert out["ff3_umd"]["strategy"]["n_days"] == n
    assert set(out) == {"capm", "ff3_umd", "ff5_umd"}