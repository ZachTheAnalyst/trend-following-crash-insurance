"""H2: Sharpe ratio test of Ledoit and Wolf (2008), Journal of Empirical 
Finance 15, 850-859, Section 3.2.2. Equation numbers refer to that paper."""

import numpy as np


from concurrent.futures import ProcessPoolExecutor


from arch import arch_model


GARCH_SCALE = 100.0 # GARCH fitted on percent returns for numerical stability


def moments(ri, rn):
    """v-hat = (mean_i, mean_n, mean of r_i ^2, mean of r_n ^2)"""
    ri, rn = np.asarray(ri, dtype=float), np.asarray(rn, dtype=float)
    return np.array([ri.mean(), rn.mean(), (ri**2).mean(), (rn**2).mean()])


def sharpe_diff(v):
    """Delta = f(v), eq. (2): Sharpe_i - Sharpe_n, per period (not annualized)."""
    a, b, c, d = v
    return a / np.sqrt(c - a ** 2) - b / np.sqrt(d-b ** 2)


def sharpe_grad(v):
    """Gradient of f, the vector below eq. (4)."""
    a, b, c, d = v
    si3 = (c - a ** 2) ** 1.5
    sn3 = (d - b **2) ** 1.5
    return np.array ([c / si3, -d / sn3, -0.5 * a / si3, 0.5 * b / sn3])


def qs_kernel(x):
    """Quadratic-spectral kernel (Andrews 1991): k(0) = 1."""
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    nz = x != 0
    z = 6 * np.pi * x[nz] / 5
    out[nz] = 25/ (12 * np.pi ** 2 * x[nz] ** 2) * (np.sin(z) / z - np.cos(z))
    return out


def _autocov_all(e):
    """G[j] = (1/T) sum_t e_(t+j) e_t' for every lag j >= 0, computed with an FFT."""
    T, p = e.shape
    n = 1 << (2* T - 1).bit_length()
    F = np.fft.rfft(e, n=n, axis=0)
    G = np.empty((T, p, p))
    for a in range(p):
        for b in range(p):
            G[:, a, b] = np.fft.irfft(F[:, a] * np.conj(F[:, b]), n=n)[:T] / T
    return G


def qs_bandwidth(e):
    """Andrews (1991) automatic QS bandwidth from univariate AR(1) fits, equal weights."""
    num = den = 0.0
    for a in range(e.shape[1]):
        x = e[:, a]
        rho = np.dot(x[1:], x[:-1]) / np.dot(x[:-1], x[:-1])
        s2 = np.mean((x[1:] - rho * x[:-1]) ** 2)
        num += 4 * rho ** 2 * s2 ** 2 / (1-rho) ** 8
        den += s2 ** 2 / (1 - rho) ** 4 
    return 1.3221 * (num / den * len(e)) ** 0.2


def hac_prewhitened_qs(y):
    """Prewhitened QS-kernel HAC estimate of Psi (Andrews and Monahan 1992), * T/(T-4)
    as in Ledoit and Wolf (2008, p. 852). y: centered T x p array."""
    y = np.asarray(y, dtype=float)
    T = len(y)
    Y1, Y0 = y[1:], y[:-1]
    A = np.linalg.solve(Y0.T @ Y0, Y0.T @ Y1).T # VAR(1) prewhitening 
    U, s, Vt = np.linalg.svd(A)
    A = U @ np.diag(np.minimum(s, 0.97)) @ Vt #Adrews-Monahan: singular values capped at 0.97
    e = Y1 - Y0 @ A.T
    S = qs_bandwidth(e)
    G = _autocov_all(e)
    w = qs_kernel(np.arange(len(e)) / S)
    Pe = w[0] * G[0] + np.tensordot(w[1:], G[1:] + np.transpose(G[1:], (0, 2, 1)), axes=(0, 0))
    B = np.linalg.inv(np.eye(y.shape[1]) - A) # recolor
    return B @ Pe @ B.T * T / (T-4)


def se_sharpe_diff(ri, rn):
    """s(Delta-hat), eq. (5): sqrt(grad' Psi grad / T), per period."""
    ri, rn = np.asarray(ri, dtype=float), np.asarray(rn, dtype=float)
    v = moments(ri, rn)
    y = np.column_stack([ri-v[0], rn - v[1], ri ** 2 - v[2], rn ** 2 - v[3]])
    g = sharpe_grad(v)
    return float(np.sqrt(g @ hac_prewhitened_qs(y) @ g / len(ri)))


def block_sum(z, b):
    """Sum of every circular block of length b, one row per starting day."""
    z = np.asarray(z, dtype=float)
    T = len(z)
    zz = np.concatenate([z, z[: b - 1]]) # wrap around 
    c = np.concatenate([np.zeros((1, z.shape[1])), np.cumsum(zz, axis=0)])
    return c[b : b +T] - c[:T]


def boot_stats(BS, starts, b):
    """Delta* and s(Delta*) for each row of block starts (paper p. 854 and eq. 8)
    BS: block sums of (r_i, r_n, r_i^2, r_n^2); starts: m x l array of start days."""
    S = BS[starts]
    l = starts.shape[1]
    v = S.sum(axis=1) / (l * b)
    Z = (S - b * v[:, None, :]) / np.sqrt(b)
    Psi = np.einsum("mli,mlj->mij", Z, Z) / l
    g = sharpe_grad(v.T).T
    se = np.sqrt(np.einsum("mi,mij,mj->m", g, Psi, g) / (l*b))
    return sharpe_diff(v.T), se


def lw_test(ri, rn, b, M, rng, chunk=100):
    """Studentized circular block bootstrap test of equal Sharpe ratios.
    p-value by eq. (9), symmetric 95% CI by eq. (7). Per-period units."""
    ri, rn = np.asarray(ri, dtype=float), np.asarray(rn, dtype=float)
    T = len(ri)
    delta = sharpe_diff(moments(ri, rn))
    se = se_sharpe_diff(ri, rn)
    d = abs(delta) / se
    BS = block_sum(np.column_stack([ri, rn, ri ** 2, rn ** 2]), b)
    l = T // b
    dstar = np.empty(M)
    for s in range(0, M, chunk):
        m = min(chunk, M - s)
        dd, ss = boot_stats(BS, rng.integers(0, T, size=(m, l)), b)
        dstar[s : s + m] = np.abs(dd - delta) / ss
    p = (np.sum(dstar >= d) + 1) / (M + 1)
    q = np.quantile(dstar, 0.95)
    return {"delta": delta, "se": se, "p": p, "ci": (delta - q * se, delta + q * se), "b": b}


# - - - block length calibration (Algorithm 3.1) - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -


def fit_calibration_model(x):
    """Semi-parametic model P-hat for Algorithm 3.1: VAR(1) mean plus constant-correlation
    GARCH(1,1) (one GARCH per series), with standardized residual pairs kept for resampling."""
    x = np.asarray(x, dtype=float)
    X = np.column_stack([np.ones(len(x) - 1), x[:-1]])
    coef = np.linalg.lstsq(X, x[1:], rcond=None)[0]
    u = x[1:] - X @ coef
    garch, z = [], []
    for k in range(2):
        res = arch_model(u[:, k] * GARCH_SCALE, mean="Zero", vol="GARCH", p=1, q=1,
                         dist="normal").fit(disp="off")
        if res.convergence_flag != 0:
            raise RuntimeError(f"GARCH fit for series {k} did not converge")
        garch.append([res.params["omega"] / GARCH_SCALE ** 2, res.params["alpha[1]"],
                      res.params["beta[1]"]])
        z.append(res.resid / res.conditional_volatility)
    return {"c": coef[0], "Phi": coef[1:].T, "garch": np.array(garch),
            "z": np.column_stack(z), "x0": x[0]}


def simulate_path(model, T, rng, burn=500):
    """One pseudo sequence of length T from the calibration model (after a burn-in)."""
    c, Phi, z = model["c"], model["Phi"], model["z"]
    om, al, be = model["garch"].T
    h = om / np.maximum(1 - al - be, 1e-6) # start at the long-run variance
    x_prev, u_prev = np.array(model["x0"], dtype=float), np.zeros(2)
    out = np.empty((T, 2))
    draws = z[rng.integers(0, len(z), size=T + burn)] # resampled shock pairs 
    for t in range(T + burn):
        h = om + al * u_prev ** 2 + be * h 
        u = np.sqrt(h) * draws[t]
        x = c + Phi @ x_prev + u
        if t >= burn:
            out[t - burn] = x
        x_prev, u_prev = x, u
    return out


def _covers(args):
    """For one pseudo sequence: does each block length's 95% CI contain the target?"""
    model, T, grid, M, target, seed = args
    rng = np.random.default_rng(seed)
    p = simulate_path(model, T, rng)
    hits = []
    for b in grid:
        lo, hi = lw_test(p[:, 0], p[:, 1], b, M, rng)["ci"]
        hits.append(lo <= target <= hi)
    return hits


def coverage(model, T, target, grid, K, M, seed, n_jobs=1):
    """Estimated calibration function g-hat(b) for each b in grid (Algorithm 3.1, steps 3-4).
    Each pseudo sequence has its own seed, so results do not depend on n_jobs."""
    seeds = np.random.SeedSequence(seed).spawn(K)
    tasks = [(model, T, list(grid), M, target, s) for s in seeds]
    if n_jobs == 1:
        rows = [_covers(t) for t in tasks]
    else: 
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            rows = list(ex.map(_covers, tasks, chunksize=max(1, K // (4 * n_jobs))))
    return np.mean(np.array(rows, dtype=float), axis=0)


def choose_block_length(grid, cover, level=0.95):
    """Algorithm 3.1, step 5: b with coverage closest to the nominal level (ties: smaller b)."""
    return grid[int(np.argmin(np.abs(np.asarray(cover) - level)))]


# - - - PeerPerformance's HAC variant (extra check only; the paper's method is above) - - - 


def parzen_kernel(x):
    """Parzen kernel, as used by PeerPerformance (Ardia and Boudt)."""
    a = np.abs(np.asarray(x, dtype=float))
    return np.where(a <= 0.5, 1 - 6 * a ** 2 + 6 * a **3,
                    np.where(a <= 1, 2 * (1-a) ** 3, 0.0))


def se_sharpe_diff_parzen(ri, rn):
    """s(Delta-hat) the way PeerPerformance 2.4.1 computes it: Parzen kernel without 
    prewhitening, bandwidth 2.6614 (alpha-hat T)^0.2 from AR(1) fits with intercept,
    times T/(T-4). Reported as a check only."""
    ri, rn = np.asarray(ri, dtype=float), np.asarray(rn, dtype=float)
    T = len(ri)
    v = moments(ri, rn)
    V = np.column_stack([ri - v[0], rn - v[1], ri ** 2 - v[2], rn ** 2 - v[3]])
    num = den = 0.0
    for k in range(4):
        x = V[:, k] - V[:, k].mean()
        X = np.column_stack([np.ones(T - 1), x[:-1]])
        coef = np.linalg.lstsq(X, x[1:], rcond=None)[0]
        s2 = np.mean((x[1:] - X @ coef) ** 2)
        rho = coef[1]
        num += 4 * rho ** 2 * s2 ** 2 / (1 - rho) ** 8
        den += s2 ** 2 / (1 - rho) ** 4
    S = 2.6614 * (num / den * T) ** 0.2
    G = _autocov_all(V)
    Psi = G[0].copy()
    j = 1
    while j < S:
        Psi += parzen_kernel(j / S) * (G[j] + G[j].T)
        j += 1
    Psi *= T / (T-4)
    g = sharpe_grad(v)
    return float(np.sqrt(g @ Psi @ g/T)) 