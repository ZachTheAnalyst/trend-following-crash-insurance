"""Unit tests for H4 (tail protection: CVaR test, drawdown measures, crash cycles)."""

import numpy as np
import pandas as pd


from src import crash
from src.h4 import (cagr, cvar, cvar_diff_se, cycle_summary, cycle_table, h4_test, max_drawdown,
                    phase_return, reading, sortino, tail_block, tail_test)
from src.h4_size import null_pair, size_check


def test_cvar_whole_tail_is_the_worst_return():
    x = np.arange(-10, 10) / 100 # 20 values, 5% of 20 = 1
    assert np.isclose(cvar(x)[0][0], 10.0)


def test_cvar_fractional_tail_weights_the_next_return():
    x = np.arange(-15, 15) / 100 # 30 values, 5% of 30 = 1.5
    expected = -100 * (-0.15 + 0.5 * -0.14) / 1.5
    assert np.isclose(cvar(x)[0][0], expected)


def test_cvar_rows_match_one_at_a_time():
    X = np.random.default_rng(1).standard_normal((5, 1182))
    rows = np.array([cvar(x)[0][0] for x in X])
    assert np.allclose(cvar(X)[0], rows)


def test_identical_series_give_zero_difference_and_p_one():
    x = np.random.default_rng(2).standard_t(5, 600) * 0.05
    r = tail_test(x, x, 3.0, np.random.default_rng(3), n_boot=199)
    assert r["difference_pct"] == 0.0
    assert r["p_one_sided"] == 1.0


def test_half_the_exposure_halves_the_cvar_and_is_detected():
    x = np.random.default_rng(4).standard_t(5, 1182) * 0.05
    r = tail_test(0.5 * x, x, 3.0, np.random.default_rng(5), n_boot=999)
    assert np.isclose(r["cvar_strategy_pct"], 0.5 * r["cvar_buy_and_hold_pct"])
    assert 0 < r["p_one_sided"] < 0.01
    assert r["lower_bound_95"] > 0
    assert 1.2 < (r["difference_pct"] - r["lower_bound_95"]) / r["se_check"] < 2.2


def test_reading_rule():
    assert reading(0.049) == "significant"
    assert reading(0.05) == "not significant"
    assert reading(0.2) == "not significant"


def test_block_length_follows_volatility_clustering():
    xs, xb = null_pair(1182, np.random.default_rng(9))
    assert tail_block(xs, xb) > 3


def test_se_check_matches_the_spread_across_samples():
    rng = np.random.default_rng(6)
    diffs, ses = [], []
    for _ in range(300):
        z = rng.standard_normal((2, 2000))
        xs, xb = z[0], 0.6 * z[0] + 0.8 * z[1]
        diffs.append(cvar(xb)[0][0] - cvar(xs)[0][0])
        ses.append(cvar_diff_se(xs, xb))
    assert abs(np.mean(ses) / np.std(diffs) - 1) < 0.15


def test_max_drawdown_cagr_and_sortino_by_hand():
    assert np.isclose(max_drawdown(np.array([0.1, -0.5, 0.2]))[0], -50.0)
    assert np.isclose(max_drawdown(np.array([-0.2, 0.1]))[0], -20.0)
    assert np.isclose(cagr(np.full(252, 0.001), 1.0)[0], 100 * (1.001 ** 252 - 1))
    e = np.array([0.02, -0.01, 0.01, -0.02])
    assert np.isclose(sortino(e)[0], 0.0)
    e = np.array([0.03, -0.01])
    assert np.isclose(sortino(e)[0], 0.01 / np.sqrt(0.0001 / 2) * np.sqrt(252))


def test_crash_phases_compound_the_right_days():
    idx = pd.bdate_range("2000-01-03", periods=6)
    r = pd.Series([0.0, 0.10, -0.20, -0.10, 0.05, 0.30], index=idx)
    assert np.isclose(phase_return(r, idx[1], idx[3]), 100 * (0.8 * 0.9 - 1))
    cycles = pd.DataFrame({"peak": [idx[1]], "trough": [idx[3]], "recovery": [pd.NaT], "depth": [-0.28]})
    t = cycle_table(r, r * 0.5, cycles)
    assert t.loc[0, "recovery"] == "open"
    assert np.isclose(t.loc[0, "buy_and_hold_recovery_pct"], 100 * (1.025 * 1.15 - 1))
    assert np.isclose(t.loc[0, "strategy_cycle_pct"], 100 * (0.8 * 0.9 * 1.05 * 1.3 - 1))


def test_cycle_summary_counts_and_ci():
    t = pd.DataFrame({f"{w}_{p}_pct": v for w, v in (("strategy", [5.0, -1.0, 3.0]),
                                                     ("buy_and_hold", [0.0, 0.0, 0.0])) for p in ("decline", "recovery", "cycle")})
    s = cycle_summary(t, np.random.default_rng(7), n_boot=999)
    assert np.isclose(s["decline"]["mean_difference_pct"], 7.0 / 3)
    assert s["decline"]["cycles_strategy_better"] == 2
    lo, hi = s["decline"]["ci95"]
    assert -1.0 <= lo <= 7.0 / 3 <= hi <= 5.0


def test_h4_runs_end_to_end_on_made_up_data():
    rng = np.random.default_rng(8)
    idx = pd.bdate_range("1990-01-01", periods=3000)
    m = rng.standard_t(4, 3000) * 0.01
    bh = pd.Series(m, index=idx)
    st = bh.where(rng.random(3000) < 0.7, 0.0001)
    ds = pd.DataFrame({"net": st, "excess": st - 0.0001})
    db = pd.DataFrame({"net": bh, "excess": bh - 0.0001})
    R_s = (1 + st).groupby(idx.to_period("M")).prod() - 1
    R_b = (1 + bh).groupby(idx.to_period("M")).prod() - 1
    cycles = crash.crash_cycles((1 + bh).cumprod(), threshold=0.10)
    out, table = h4_test(R_s, R_b, ds, db, cycles, n_boot=199)
    assert out["monthly_cvar_test"]["n_months"] == len(R_s)
    assert len(out["monthly_cvar_fixed_blocks"]) == 2
    assert out["monthly_cvar_test"]["reading"] in ("significant", "not significant")
    assert len(table) == len(cycles)
    assert out["daily"]["cvar_daily_pct"]["difference"] < 0
    assert out["daily"]["cvar_daily_pct"]["p_one_sided"] < 0.05
    years = (idx[-1] - idx[0]).days / 365.25
    assert np.isclose(out["daily"]["cagr_pct"]["buy_and_hold"], cagr(bh.to_numpy(), years)[0])
    d = out["daily"]
    assert np.isclose(d["calmar"]["strategy"], d["cagr_pct"]["strategy"] / abs(d["max_drawdown_pct"]["strategy"]))
    m = out["monthly_cvar_test"]
    assert np.isclose(m["cvar_strategy_pct"], cvar(R_s.to_numpy())[0][0])


def test_size_check_returns_a_rate_per_block_rule():
    rates = size_check(R=5, T=300, n_boot=99)
    assert set(rates) == {"politis_white", "fixed_12", "fixed_60"}
    assert all(0.0 <= v <= 1.0 for v in rates.values())