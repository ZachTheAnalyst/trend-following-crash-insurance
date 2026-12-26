"""Tests for the H2 run script, on fake data only."""


import numpy as np


from src import h2, h2_run
from src.h2_size import size_model


def _fake_returns(T=1500):
    m = size_model(n=5000)
    m["c"] = np.array([0.00045, 0.0003])
    p = h2.simulate_path (m, T, np.random.default_rng(0))
    return 0.6 * p[:, 0], p[:, 1]


def test_h2_test_is_reproducible_serial_or_parallel():
    ri, rn = _fake_returns()
    a = h2_run.h2_test(ri, rn, n_jobs=1, K=6, M_cal=19, M_final=99)
    b = h2_run.h2_test(ri, rn, n_jobs=2, K=6, M_cal=19, M_final=99)
    assert a == b
    assert a["block_length"] in a["calibration"]["grid"]
    assert a["reading"] in ("meaningful", "trivial", "not significant")
    lo, hi = a["ci95"]
    assert lo < a["delta_sharpe"] < hi 


def test_grid_extends_only_when_80_wins(monkeypatch):
    """Fake coverage when 80 wins: the grid must extend to 160 and 320, and 160 wins."""
    ri, rn = _fake_returns(600)
    calls = []


    def fake_coverage(model, T, target, grid, K, M, seed, n_jobs):
        calls.append(list(grid))
        if grid == h2_run.GRID:
            return np.array([0.99 if b ==80 else 0.80 for b in grid])
        return np.array([0.97, 0.99])

    
    monkeypatch.setattr(h2, "coverage", fake_coverage)
    out = h2_run.h2_test(ri, rn, K=2, M_cal=9, M_final=19)
    assert calls == [h2_run.GRID, h2_run.EXTEND]
    assert out["block_length"] == 160