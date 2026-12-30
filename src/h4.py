"""H4: tail protection (plan secondary test 5). One-sided bootstrap test of monthly 5% CVaR."""


import json
import sys
from pathlib import Path


import numpy as np
import pandas as pd
from scipy.stats import norm


from src import crash, data, portfolio, power, rules
from src.h1 import calendar_months


TAIL = 0.05
N_BOOT = 10_000
FIXED_BLOCKS = (12, 60) # months, about 252 and 1,260 days as in the power analysis
HLZ_P = 0.00135 # one-sided p-value of t = 3.0 (Harvey, Liu and Zhu 2016)


def cvar(x, tail=TAIL):
    """CVaR as a positive loss in percent, per row (Acerbi and Tasche 2002), and the tail quantile."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    na = x.shape[1] * tail
    k = int(np.floor(na + 1e-9))
    part = np.partition(x, k, axis=1)
    worst = part[:, :k].sum(axis=1) + (na - k) * part[:, k]
    return -100.0 * worst/na, part[:, k]


def cvar_diff_se(rs, rb, tail=TAIL):
    """Newey-West standard error of CVaR(buy-and-hold) - CVaR(strategy), from the influence
    function psi_t = -100 [min(x_t - q, 0) / tail + q] - CVaR (Chen 2008)."""
    psi = []
    for x in (rb, rs):
        c, q = cvar(x, tail) 
        psi.append(-100.0 * (np.minimum(x - q[0], 0.0) / tail + q[0]) - c[0])
    z = psi[0] - psi[1]
    return float(np.sqrt(power._nw_var_rows((z - z.mean())[None, :], power.nw_lag(len(z)))[0]))


def tail_block(rs, rb):
    """Politis-White block length on absolute returns; the larger of the two series."""
    return max(power.pw_block_length(np.abs(rs)), power.pw_block_length(np.abs(rb)))


def tail_test(rs, rb, block, rng, n_boot=N_BOOT, chunk=500):
    """H0: D = 0 against D > 0, where D = CVaR(buy-and-hold) - CVaR(strategy).
    
    Paired stationary bootstrap, centered at D: p = (1 + #{D* - D >= D}) / (n_boot + 1).
    The normal test on D / se (influence-function Newey-West se) is reported as a check."""
    rs, rb = np.asarray(rs, dtype=float), np.asarray(rb, dtype=float)
    n = len(rs)
    cs, cb = cvar(rs)[0][0], cvar(rb)[0][0]
    d = cb - cs
    dev = []
    done = 0
    while done < n_boot:
        k = min(chunk, n_boot - done)
        idx = power.stationary_indices_2d(n, n, block, rng, k)
        dev.append(cvar(rb[idx])[0] - cvar(rs[idx])[0] - d)
        done += k
    dev = np.concatenate(dev)
    se = cvar_diff_se(rs, rb)
    z = d / se if se > 0 else 0.0
    return {"cvar_strategy_pct": cs, "cvar_buy_and_hold_pct": cb, "difference_pct": d,
            "lower_bound_95": d - np.quantile(dev, 0.95),
            "p_one_sided": (1.0 + np.sum(dev >= d)) / (n_boot + 1.0),
            "se_check": se, "z_check": z,"block_length": block, "n_boot": n_boot, 
            "p_normal_check": float(norm.sf(z))}


def reading(p):
    """The logged reading rule for the one-sided p-value."""
    return "significant" if p < 0.05 else "not significant"


def max_drawdown(r):
    """Largest fall of wealth from its running peak, percent (negative), per row."""
    w = np.exp(np.cumsum(np.log1p(np.atleast_2d(r)), axis=1))
    peak = np.maximum(np.maximum.accumulate(w, axis=1), 1.0)
    return 100.0 * (w / peak - 1.0).min(axis=1)


def cagr(r, years):
    """Compound annual growth rate, percent, per row."""
    return 100.0 * np.expm1(np.log1p(np.atleast_2d(r)).sum(axis=1) / years)


def sortino(excess):
    """Annualized sortino ratio: mean daily excess return over downside deviation (target 0)."""
    e = np.atleast_2d(excess)
    downside = np.sqrt(np.mean(np.minimum(e, 0.0) ** 2, axis = 1))
    return e.mean(axis=1) / downside * np.sqrt(252)


def describe(net, excess, years):
    """Daily measures per row: CVaR, max drawdown, CAGR, Sortino, Calmar."""
    mdd, g = max_drawdown(net), cagr(net, years)
    return {"cvar_daily_pct": cvar(net)[0], "max_drawdown_pct": mdd, "cagr_pct": g,
            "sortino": sortino(excess), "calmar": g / np.abs(mdd)}


def daily_measures(ds, db, block, rng, n_boot=N_BOOT, chunk=100):
    """Daily measures with 95% percentile CIs from a paired stationary bootstrap of days,
    and the one-sided bootstrap p-value for daily CVaR (as in tail_test)."""
    years = (ds.index[-1] - ds.index[0]).days / 365.25
    n = len(ds)
    s_net, b_net = ds["net"].to_numpy(), db["net"].to_numpy()
    s_ex, b_ex = ds["excess"].to_numpy(), db["excess"].to_numpy()
    point_s, point_b = describe(s_net, s_ex, years), describe(b_net, b_ex, years)
    draws_s = {m: [] for m in point_s}
    draws_b = {m: [] for m in point_b}
    done = 0
    while done < n_boot:
        k = min(chunk, n_boot - done)
        idx = power.stationary_indices_2d(n, n, block, rng, k)
        one_s, one_b = describe(s_net[idx], s_ex[idx], years), describe(b_net[idx], b_ex[idx], years)
        for m in draws_s:
            draws_s[m].append(one_s[m])
            draws_b[m].append(one_b[m])
        done += k
    out = {"block_length_days": block, "years": years}
    for m in point_s:
        s, b = np.concatenate(draws_s[m]), np.concatenate(draws_b[m])
        ps, pb = point_s[m][0], point_b[m][0]
        out[m] = {"strategy": ps, "strategy_ci95": np.quantile(s, [0.025, 0.975]).tolist(),
                  "buy_and_hold": pb, "buy_and_hold_ci95": np.quantile(b, [0.025, 0.975]).tolist(),
                  "difference": ps - pb, "difference_ci95": np.quantile(s - b, [0.025, 0.975]).tolist()}
    d = point_b["cvar_daily_pct"][0] - point_s["cvar_daily_pct"][0]
    dev = np.concatenate(draws_b["cvar_daily_pct"]) - np.concatenate(draws_s["cvar_daily_pct"]) - d
    out["cvar_daily_pct"]["p_one_sided"] = (1.0 + np.sum(dev >= d)) / (n_boot + 1.0)
    return out



def phase_return(r, start, end):
    """Compounded return over the days after 'start' through 'end', percent."""
    sag = r[(r.index > start) & (r.index <= end)]
    return 100.0 * (np.prod(1.0 + sag.to_numpy()) - 1.0)


def cycle_table(rs, rb, cycles):
    """Strategy and buy-and-hold returns in each crash cycle: decline, recovery, whole cycle."""
    rows = []
    for _, c in cycles.iterrows():
        end = c["recovery"] if pd.notna(c["recovery"]) else rs.index[-1]
        row = {"peak": str(c["peak"].date()), "trough": str(c["trough"].date()),
                "recovery": str(c["recovery"].date()) if pd.notna(c["recovery"]) else "open",
                "market_depth_pct": 100.0 * c["depth"]}
        for who, r in (("strategy", rs), ("buy_and_hold", rb)):
            row[f"{who}_decline_pct"] = phase_return(r, c["peak"], c["trough"])
            row[f"{who}_recovery_pct"] = phase_return(r, c["trough"], end)
            row[f"{who}_cycle_pct"] = phase_return(r, c["peak"], end)
        rows.append(row)
    return pd.DataFrame(rows)


def cycle_summary(table, rng, n_boot=N_BOOT):
    """Mean strategy-minus-buy-and-hold return per phase; 95% CI from resampling cycles."""
    out = {}
    for phase in ("decline", "recovery", "cycle"):
        d = (table[f"strategy_{phase}_pct"] - table[f"buy_and_hold_{phase}_pct"]).to_numpy()
        means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
        out[phase] = {"mean_difference_pct": d.mean(),
                      "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
                      "n_cycles": len(d), "cycles_strategy_better": int(np.sum(d > 0))}
    return out


def h4_test(R_s, R_b, ds, db, cycles, seed=power.SEED, n_boot=N_BOOT):
    """All of H4. R_s, R_b: monthly net returns. ds, db: daily frames with columns net, excess."""
    rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    rs, rb = R_s.to_numpy(), R_b.to_numpy()
    main = tail_test(rs, rb, tail_block(rs, rb), rng[0], n_boot)
    main["n_months"] = len(rs)
    main["reading"] = reading(main["p_one_sided"])
    main["passes_t3_hurdle"] = bool(main["p_one_sided"] < HLZ_P)
    fixed = [tail_test(rs, rb, b, rng[1 + i], n_boot) for i, b in enumerate(FIXED_BLOCKS)]
    block_d = tail_block(ds["net"].to_numpy(), db["net"].to_numpy())
    daily = daily_measures(ds, db, block_d, rng[3], n_boot)
    table = cycle_table(ds["net"], db["net"], cycles)
    out = {"monthly_cvar_test": main, "monthly_cvar_fixed_blocks": fixed, "daily": daily,
           "crash_cycles": cycle_summary(table, rng[4], n_boot)}
    return out, table 


def run(raw_dir, out_dir):
    raw = Path(raw_dir)
    ret = data.load_industry(raw / "49_Industry_Portfolios_daily_CSV.zip", "vw")
    ff3 = data.load_ff3(raw / "F-F_Research_Data_Factors_daily_CSV.zip")
    rf = ff3["RF"].reindex(ret.index)
    active = data.active_mask(ret)
    start = rules.evaluation_start(ret.index, data.first_evaluation_date(ret))
    port = portfolio.strategy_portfolio(ret, rf, portfolio.signals_50_200(ret), active)
    port = portfolio.evaluation_frame(port, start)
    R_s, R_b = calendar_months(port["net"], ret.index), calendar_months(port["bh"], ret.index)
    ds = pd.DataFrame({"net": port["net"], "excess": port["net"] - port["rf"]})
    db = pd.DataFrame({"net": port["bh"], "excess": port["bh"] - port["rf"]})
    cycles = crash.crash_cycles(data.total_return_index(data.market_return(ff3)))
    out, table = h4_test(R_s, R_b, ds, db, cycles)
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / "h4_primary.json").write_text(json.dumps(out, indent=2, default=float))
    table.to_csv(path / "h4_crash_cycles.csv", index=False)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[3] != "--confirm-unblind":
        sys.exit("usage: python -m src.h4 <raw data folder> <output folder> --confirm-unblind\n" 
        "This runs H4 on the real data. Run it only once, from a clean, pushed commit.")
    print(json.dumps(run(sys.argv[1], sys.argv[2]), indent=2, default=float))