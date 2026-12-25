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