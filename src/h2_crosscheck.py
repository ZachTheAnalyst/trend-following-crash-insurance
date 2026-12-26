"""Cross-check of the H2 code against the R package PeerPerformance on fake data.


Step 1: python -m src.h2_crosscheck make        (writes the fake dataset)
Step 2: Rscript r/h2_crosscheck.R              (PeerPerformance's numbers)
Step 3: python -m src.h2_crosscheck compare     (side-by-side table)
"""


import sys
from pathlib import Path


import numpy as np
import pandas as pd


from src import h2, power
from src.h2_size import size_model


OUT = Path("results/h2")
T = 5000


def make():
    m = size_model(n=20_000)
    m["c"] = np.array([0.00045, 0.0003]) # unequal Sharpe ratios
    p = h2.simulate_path(m, T, np.random.default_rng(power.SEED))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ri": 0.6 * p[:, 0], "rn": p[:, 1]}).to_csv(OUT / "crosscheck_data.csv", index=False)


def compare():
    d = pd.read_csv(OUT / "crosscheck_data.csv")
    ri, rn = d["ri"].to_numpy(), d["rn"].to_numpy()
    r = pd.read_csv(OUT / "crosscheck_r.csv").set_index("quantity")["value"]
    n = len(ri)
    v = h2.moments(ri, rn)
    delta = h2.sharpe_diff(v)
    y = np.column_stack([ri - v[0], rn - v[1], ri ** 2 - v[2], rn ** 2 - v[3]])
    g = h2.sharpe_grad(v)
    se_plain = np.sqrt(g @ (y.T @ y / n) @ g / n)
    # PeerPerformance divides by n - 1 in the Sharpe ratios and plain coveriance: 
    f = np.sqrt((n-1) / n)
    boot = h2.lw_test(ri, rn, 5, 4999, np.random.default_rng(power.SEED))
    rows = [
        ("delta (exact, after n-1 factor)", delta * f, r["delta"]),
        ("t plain (exact, after n-1 factor)", delta / se_plain * (n - 1) / n, r ["t_plain"]),
        ("t HAC, parzen (exact)", delta * f / h2.se_sharpe_diff_parzen(ri, rn), r["t_hac"] ),
        ("t HAC, paper's QS vs Parzen (close)", delta * f / h2.se_sharpe_diff(ri, rn), r["t_hac"] ),
        ("bootstrap p, b = 5 (close)", boot["p"], r["p_boot_b5"]),
    ]
    table = pd.DataFrame(rows, columns=["quantity", "ours", "PeerPerformance"])
    table["difference"] = table ["ours"] - table["PeerPerformance"]
    table.to_csv(OUT / "crosscheck.csv", index=False)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.10g}"))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("make", "compare"):
        sys.exit("usage: python -m src.h2_crosscheck make|compare")
    make() if sys.argv[1] == "make" else compare()