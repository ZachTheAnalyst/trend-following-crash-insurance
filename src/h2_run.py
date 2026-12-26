"""H2 on the real data: Ledoit-Wolf (2008) test of equal Sharpe ratios, 50/200 strategy vs
buy-and-hold, daily excess returns, 1927-06-30 to 2025-12-31. Choices logged in the README.

python -m src.h2_run <raw data folder> <output folder> --confirm-unblind
"""


import json
import math
import os
import sys
import time
from pathlib import Path


import numpy as np
import pandas as pd 


from src import data, h2, portfolio, power, rules


GRID = [1, 2, 5, 10, 20, 40, 80]
EXTEND = [160, 320] # used only if b = 80 wins
K = 5000
M_CAL = 499
M_FINAL = 9999
ANN = math.sqrt(252)


def daily_excess(ret, rf):
    """Daily net strategy and buy-and-hold returns minus the T-bill rate, built as in H1."""
    active = data.active_mask(ret)
    start = rules.evaluation_start(ret.index, data.first_evaluation_date(ret))
    port = portfolio.strategy_portfolio(ret, rf, portfolio.signals_50_200(ret), active)
    port = portfolio.evaluation_frame(port, start)
    return port["net"] - port["rf"], port["bh"] - port["rf"] 


def _p_normal(z):
    """Two-sided normal p-value."""
    return math.erfc(abs(z) / math.sqrt(2))


def h2_test(ri, rn, n_jobs=1, K=K, M_cal=M_CAL, M_final=M_FINAL, seed=power.SEED):
    """Calibrate b (Algorithm 3.1), run the final test, and the reported checks."""
    ri, rn = np.asarray(ri, dtype=float), np.asarray(rn, dtype=float)
    T = len(ri)
    v = h2.moments(ri, rn)
    delta = h2.sharpe_diff(v)
    model = h2.fit_calibration_model(np.column_stack([ri, rn]))
    grid = list(GRID)
    cover = list(h2.coverage(model, T, delta, grid, K, M_cal, seed, n_jobs))
    b = h2.choose_block_length(grid, cover)
    if b == GRID [-1]:
        cover += list(h2.coverage(model, T, delta, EXTEND, K, M_cal, seed, n_jobs))
        grid += EXTEND
        b = h2.choose_block_length(grid, cover)
    test = h2.lw_test(ri, rn, b, M_final, np.random.default_rng(np.random.SeedSequence(seed)))
    se_parzen = h2.se_sharpe_diff_parzen(ri, rn)
    mean_d, se_d, t_d = power.nw_t(ri - rn)
    d_ann = delta * ANN
    lo, hi = test["ci"]
    p = float(test["p"])
    if p < 0.05 and abs(d_ann) >= 0.10:
        reading = "meaningful"
    elif p < 0.05:
        reading = "trivial"
    else: 
        reading = "not significant"
    return{
        "n_days": T,
        "sharpe_strategy": float(v[0] / math.sqrt(v[2] - v[0] ** 2) * ANN),
        "sharpe_buy_hold": float(v[1] / math.sqrt(v[3] - v[1] ** 2) * ANN),
        "delta_sharpe": float(d_ann),
        "ci95": [float(lo * ANN), float(hi * ANN)],
        "p_boot": p,
        "block_length": int(b),
        "calibration": {"grid": grid, "coverage": [float(c) for c in cover], "K": K, "M": M_cal},
        "M_final": M_final,
        "p_hac_qs": _p_normal(delta / test["se"]),
        "p_hac_parzen_check": _p_normal(delta / se_parzen),
        "mean_excess_diff_pct_per_year": float(mean_d * 252 * 100),
        "mean_excess_nw_t": float(t_d),
        "mean_excess_nw_p": _p_normal(t_d),
        "reading": reading,
        "garch": model["garch"].tolist(),
        "seed": seed, 
    }


def run(raw_dir, out_dir):
    raw = Path(raw_dir)
    ret = data.load_industry(raw / "49_Industry_Portfolios_daily_CSV.zip", "vw")
    ff3 = data.load_ff3(raw / "F-F_Research_Data_Factors_daily_CSV.zip")
    rf = ff3["RF"].reindex(ret.index)
    ri, rn = daily_excess(ret, rf)
    n_jobs = os.cpu_count() or 1
    print(f"{len(ri)} days, {n_jobs} cores. Calibration: {K} simulated datasets. "
          "This can take an hour or more.")
    t0 = time.time()
    out = h2_test(ri, rn, n_jobs=n_jobs)
    out["first_day"], out["last_day"] = str(ri.index[0].date()), str(ri.index[-1].date())
    out["minutes"] = round((time.time() - t0) / 60, 1)
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / "h2_primary.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(out["calibration"]).drop(columns=["K", "M"]).to_csv(
        path / "h2_calibration.csv", index=False)
    return out


if __name__ == "__main__":
    if len(sys.argv) !=4 or sys.argv[3] != "--confirm-unblind":
        sys.exit("usage: python -m src.h2_run <raw data folder> <output folder> --confirm-unblind\n"
                 "This runs H2 on the real data. Run it only once, from a clean, pushed commit.")
    print(json.dumps(run(sys.argv[1], sys.argv[2]), indent=2))
    
