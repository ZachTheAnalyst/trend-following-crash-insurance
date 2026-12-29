"""H3: factor alphas of the 50/200 strategy (plan secondary test 3), Newey-West errors."""


import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import data
from src.h2_run import _p_normal, daily_excess
from src.power import nw_lag

Z95 = 1.96
FF5_START = "1963-07-01"
MODELS = {
    "capm": ("ff3", ["Mkt-RF"]),
    "ff3_umd": ("ff3", ["Mkt-RF", "SMB", "HML", "Mom"]),
    "ff5_umd": ("ff5", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]),
}


def nw_ols(y, X, lag=None):
    """OLS of y on X (first column = constant) with Newey-West (Bartlett) standard errors."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    lag = nw_lag(len(y)) if lag is None else lag
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    g = X * (y - X @ beta)[:, None]
    S = g.T @ g
    for j in range(1, lag + 1):
        G = g[j:].T @ g[:-j]
        S = S + (1.0 - j / (lag + 1.0)) * (G + G.T)
    A = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(A @ S @ A))
    return beta, se, lag


def factor_regression(y, factors, cols):
    """Regress daily excess returns y on the factor columns. Every day of y must have factors."""
    f = factors[cols].reindex(y.index)
    if f.isna().any().any():
        raise ValueError("factor data missing on some days of the sample")
    X = np.column_stack([np.ones(len(y)), f.to_numpy()])
    beta, se, lag = nw_ols(y.to_numpy(), X)
    t = beta / se
    resid = y.to_numpy() - X @ beta
    yd = y.to_numpy() - y.mean()
    a, s = beta[0] * 252 * 100, se[0] * 252 * 100
    return {
        "n_days": len(y), "first_day": str(y.index[0].date()), "last_day": str(y.index[-1].date()),
        "nw_lag": lag,
        "alpha_pct_per_year": a, "alpha_ci95": [a - Z95 * s, a + Z95 * s],
        "alpha_t": t[0], "alpha_p": _p_normal(t[0]),
        "loadings": dict(zip(cols, beta[1:].tolist())), "loading_t": dict(zip(cols, t[1:].tolist())),
        "r2": 1 - (resid @ resid) / (yd @ yd),
        "reading": "significant" if _p_normal(t[0]) < 0.05 else "not significant",
    }


def h3_test(ri, rn, ff3, ff5, mom):
    """Alphas of the strategy (the H3 tests) and of buy-and-hold (context), per factor model."""
    files = {"ff3": ff3.join(mom, how="left"), "ff5": ff5.join(mom, how="left")}
    out = {}
    for name, (src, cols) in MODELS.items():
        out[name] = {}
        for who, y in (("strategy", ri), ("buy_and_hold", rn)):
            yy = y.loc[FF5_START:] if src == "ff5" else y
            out[name][who] = factor_regression(yy, files[src], cols)
    return out


def run(raw_dir, out_dir):
    raw = Path(raw_dir)
    ret = data.load_industry(raw / "49_Industry_Portfolios_daily_CSV.zip", "vw")
    ff3 = data.load_ff3(raw / "F-F_Research_Data_Factors_daily_CSV.zip")
    ff5 = data.load_ff5(raw / "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip")
    mom = data.load_momentum(raw / "F-F_Momentum_Factor_daily_CSV.zip")
    ri, rn = daily_excess(ret, ff3["RF"].reindex(ret.index))
    out = h3_test(ri, rn, ff3, ff5, mom)
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / "h3_primary.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[3] != "--confirm-unblind":
        sys.exit("usage: python -m src.h3 <raw data folder> <output folder> --confirm-unblind\n"
                 "This runs H3 on the real data. Run it only once, from a clean, pushed commit.")
    print(json.dumps(run(sys.argv[1], sys.argv[2]), indent=2))