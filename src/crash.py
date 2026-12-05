"""Crash cycles and the crash-dependence check (pre-registration, plan item 11).

A crash cycle is every episode in which the market total-return index falls 20% 
or more below its prior peak. Peak: the last record high before the drop. 
Trough: the lowest close before recovery. Recovery: the first close at or above 
the old peak. A cycle not recovered by the end of the sample is open.
"""

import pandas as pd


def crash_cycles(level, threshold=0.20):
    """Crash cycles in an index level series.

    Returns a DataFrame with columns peak, trough, recovery (NaT if open) and
    depth (trough / peak -1).
    """
    peak_date, peak_val = level.index[0], level.iloc[0]
    in_crash = False
    trough_date = trough_val = None
    rows = []
    for date, x in level.items():
        if not in_crash:
            if x >= peak_val:
                peak_date, peak_val = date, x # new record high
            elif x <= peak_val * (1 - threshold):
                in_crash = True # fell 20% or more: a crash cycle starts
                trough_date, trough_val = date, x
        else:
            if x < trough_val:
                trough_date, trough_val = date, x # new low inside the cycle
            elif x >= peak_val:
                rows.append((peak_date, trough_date, date, trough_val / peak_val - 1))
                in_crash = False # recovered: back to looking for record highs
                peak_date, peak_val = date, x
    if in_crash:
        rows.append((peak_date, trough_date, pd.NaT, trough_val / peak_val - 1))
    return pd.DataFrame(rows, columns=["peak", "trough", "recovery", "depth"])


def cycle_months(cycle, end="2025-12"):
    """Calendar months from the peak month through the recovery month (or 'end' if open)."""
    last = cycle["recovery"] if pd.notna(cycle["recovery"]) else pd.Timestamp(end)
    return pd.period_range(cycle["peak"].to_period("M"), last.to_period("M"), freq="M")


def drop_months(R, months):
    """Monthly series R without the given calendar months."""
    return R[~R.index.isin(months)]


def monthly_series(ret, rf):
    """Monthly net strategy and buy-and-hold returns, built exactly as in H1."""
    from src import data, h1, portfolio, rules

    active = data.active_mask(ret)
    start = rules.evaluation_start(ret.index, data.first_evaluation_date(ret))
    port = portfolio.strategy_portfolio(ret, rf, portfolio.signals_50_200(ret), active)
    port = portfolio.evaluation_frame(port, start)
    return h1.calendar_months(port["net"], ret.index), h1.calendar_months(port["bh"], ret.index)


def run(raw_dir, out_dir):
    """H1 rerun on the full sample, without 1929-1939, and without each crash cycle."""
    from pathlib import Path

    import numpy as np

    from src import data, h1, power

    raw = Path(raw_dir)
    ret = data.load_industry(raw / "49_Industry_Portfolios_daily_CSV.zip", "vw")
    ff3 = data.load_ff3(raw / "F-F_Research_Data_Factors_daily_CSV.zip")
    rf = ff3["RF"].reindex(ret.index)
    R_s, R_b = monthly_series(ret, rf)
    cycles = crash_cycles(data.total_return_index(data.market_return(ff3)))

    runs = {
        "full sample (must equal H1)": pd.PeriodIndex([], freq="M"),
        "without 1929-1939": pd.period_range("1929-01", "1939-12", freq="M"),
    }
    for _, c in cycles.iterrows():
        runs[f"without cycle from {c['peak'].date()}"] = cycle_months(c)

    rows = []
    for name, months in runs.items():
        s, b = drop_months(R_s, months), drop_months(R_b, months)
        rng = np.random.default_rng(np.random.SeedSequence(power.SEED))
        out = h1.h1_test(s.to_numpy(), b.to_numpy(), rng)
        rows.append({
            "run": name,
            "months_dropped": len(R_s) - len(s),
            "n_months": out["n_months"],
            "delta_ce_pct": round(out["delta_ce_pct"], 2),
            "ci_boot_t_lo": round(out["ci95_boot_t"][0], 2),
            "ci_boot_t_hi": round(out["ci95_boot_t"][1], 2),
            "ci_pct_lo": round(out["ci95_percentile"][0], 2),
            "ci_pct_hi": round(out["ci95_percentile"][1], 2),
            "p_boot": round(out["p_boot"], 3),
        })

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cycles.to_csv(out_path / "crash_cycles.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(out_path / "crash_dependence.csv", index=False)
    return cycles, table


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        sys.exit("usage: python -m src.crash <raw data folder> <output folder>")
    cycles, table = run(sys.argv[1], sys.argv[2])
    print(cycles.to_string())
    print()
    print(table.to_string(index=False))