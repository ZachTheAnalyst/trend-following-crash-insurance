"""H2 size check: rejection rate of the Ledoit-Wolf test when the two Sharpe ratios are
truly equal. Fake data only; no real return is read. Design logged in the README."""


import os
import sys
from concurrent.futures import ProcessPoolExecutor


import numpy as np


from src import h2, power


def size_model(rho=0.9, alpha=0.08, beta=0.90, daily_sd=0.01, mean=0.0003, n=100_000, seed=0):
    """Identical GARCH(1,1) marginals with shock correlation rho (calibration-model format)."""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n, 2))
    z = np.column_stack([e[:, 0], rho * e[:, 0] + np.sqrt(1 - rho ** 2) * e[:, 1]])
    om = daily_sd ** 2 * (1 - alpha - beta)
    return {"c": np.array([mean, mean]), "Phi": np.zeros((2, 2)),
            "garch": np.array([[om, alpha, beta], [om, alpha, beta]]),
            "z": z, "x0": np.array([mean, mean])}


def _one(args):
    """One fake dataset: does the test reject at 5% for each block length?"""
    model, T, grid, M, seed, scale = args
    rng = np.random.default_rng(seed)
    p = h2.simulate_path(model, T, rng)
    ri, rn = scale * p[:, 0], p[:, 1] # scaling leaves the Sharpe ratio unchanged
    return [h2.lw_test(ri, rn, b, M, rng)["p"] < 0.05 for b in grid]


def size_check(T=26_000, grid=(1, 5, 20, 80), R=500, M=499, seed=power.SEED, scale=0.6, n_jobs=1):
    """Rejection rate at alpha = 0.05 for each block length in grid."""
    model = size_model()
    seeds = np.random.SeedSequence(seed).spawn(R)
    tasks = [(model, T, list(grid), M, s, scale) for s in seeds]
    if n_jobs == 1:
        rows = [_one(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            rows = list(ex.map(_one, tasks, chunksize=max(1, R // (4 * n_jobs))))
    return dict(zip(grid, np.mean(np.array(rows, dtype=float), axis=0)))


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit("usage: python -m src.h2_size")
    for b, rate in size_check(n_jobs=os.cpu_count()).items():
        print(f"block length {b:>3}: rejection rate {rate:.3f}")