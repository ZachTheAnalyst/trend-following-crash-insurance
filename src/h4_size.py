"""H4 size check on made-up data: two monthly series with the same tail, so the true D is 0."""


import sys


import numpy as np


from src import power
from src.h4 import FIXED_BLOCKS, tail_block, tail_test


def null_pair(T, rng, rho=0.77, a=0.10, b=0.85, df=5, vol=0.05, mean=0.008):
    """Two series sharing one GARCH(1,1) volatility and a common t shock, so both have 
    the same distribution (equal CVaR) with correlation rho."""
    z = rng.standard_t(df, (3, T)) * np.sqrt((df - 2) / df)
    x = np.empty((2, T))
    h, u = vol ** 2, 0.0
    for t in range(T):
        h = vol ** 2 * (1 - a - b) + a * u ** 2 + b * h
        s = np.sqrt(h)
        common = np.sqrt(rho) * z[0, t]
        x[0, t] = mean + s * (common + np.sqrt(1 - rho) * z[1, t])
        x[1, t] = mean + s * (common + np.sqrt(1 - rho) * z[2, t])
        u = s * z[0, t]
    return x[0], x[1]


def size_check(R=1000, T=1182, n_boot=999, seed=power.SEED):
    """Share of R made-up datasets where the one-sided test rejects at 5%, per block rule."""
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    rej = {"politis_white": 0, **{f"fixed_{b}": 0 for b in FIXED_BLOCKS}}
    for _ in range(R):
        xs, sb = null_pair(T, rng)
        blocks = {"politis_white": tail_block(xs, sb), **{f"fixed_{b}": b for b in FIXED_BLOCKS}}
        for name, block in blocks.items():
            rej[name] += tail_test(xs, sb, block, rng, n_boot)["p_one_sided"] < 0.05
    return {name: count / R for name, count in rej.items()}


if __name__ == "__main__":
    print(size_check(R=int(sys.argv[1]) if len(sys.argv) > 1 else 1000))