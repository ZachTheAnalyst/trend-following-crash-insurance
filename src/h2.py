"""H2: Sharpe ratio test of Ledoit and Wolf (2008), Journal of Empirical 
Finance 15, 850-859, Section 3.2.2. Equation numbers refer to that paper."""

import numpy as np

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
