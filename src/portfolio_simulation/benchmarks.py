"""Analytical benchmarks for portfolio choice: Markowitz and Merton.

All quantities are per period (one trading day) and `mu` is the expected *simple* return
rate: E[S_{t+1}/S_t] = exp(mu), as in `simulation.py`.
"""

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize, minimize_scalar

Array = NDArray[np.float64]


def equal_weights(n: int) -> Array:
    return np.full(n, 1.0 / n)


def min_variance_weights(cov: Array) -> Array:
    """Global minimum variance portfolio, w = S^-1 1 / (1' S^-1 1).

    Lagrangian of min w'Sw s.t. 1'w = 1:  2 S w = lambda 1  ->  w proportional to S^-1 1.
    Short positions are allowed.
    """
    x = np.linalg.solve(cov, np.ones(len(cov)))
    return x / x.sum()


def merton_weights(mu: Array, cov: Array, rf: float, gamma: float = 1.0) -> Array:
    """Merton / mean-variance fraction in risky assets, w = (1/gamma) S^-1 (mu - rf).

    The remainder 1 - sum(w) sits in the risk-free asset. For one asset this is the
    classical (mu - r) / (gamma sigma^2). gamma = 1 corresponds to log utility (Kelly).
    """
    return np.linalg.solve(cov, mu - rf) / gamma


def markowitz_long_only(mu: Array, cov: Array, rf: float = 0.0, gamma: float = 1.0) -> Array:
    """Long-only, fully invested-with-cash mean-variance optimum.

    max_w  w'(mu - rf) - gamma/2 w'Sw   s.t.  w >= 0, 1'w <= 1  (KKT solved numerically by SLSQP).
    Returns weights of risky assets; cash = 1 - sum(w).
    """
    n = len(mu)
    # Daily quantities are ~1e-4, below SLSQP's default tolerances; rescale the objective.
    scale = 1.0 / max(float(np.abs(mu - rf).max()), 1e-12)
    res = minimize(
        lambda w: -scale * (w @ (mu - rf) - 0.5 * gamma * w @ cov @ w),
        x0=np.full(n, 1.0 / (n + 1)),
        jac=lambda w: -scale * ((mu - rf) - gamma * cov @ w),
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "ineq", "fun": lambda w: 1.0 - w.sum()}],
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 500},
    )
    return np.clip(res.x, 0.0, 1.0)


def expected_log_growth(
    pi: float, mu: float, sigma: float, rf: float = 0.0, n_nodes: int = 80
) -> float:
    """E[ln(1 + pi (e^R - 1) + (1 - pi) rf-growth)] for one risky asset, as an integral.

    R ~ N(mu - sigma^2/2, sigma^2) is the log-return. The expectation is the integral of
    ln(...) against the normal density, evaluated by Gauss-Hermite quadrature:
    int g(x) e^{-x^2} dx ~ sum_k w_k g(x_k), after substituting R = m + sqrt(2) sigma x.
    """
    x, w = np.polynomial.hermite.hermgauss(n_nodes)
    r = (mu - 0.5 * sigma**2) + np.sqrt(2.0) * sigma * x
    growth = 1.0 + pi * (np.exp(r) - np.exp(rf)) + np.exp(rf) - 1.0
    return float(np.sum(w * np.log(np.maximum(growth, 1e-12))) / np.sqrt(np.pi))


def optimal_fraction_numeric(
    mu: float, sigma: float, rf: float = 0.0, bounds: tuple[float, float] = (0.0, 1.0)
) -> float:
    """Exact (numerical) maximiser of expected log growth over the risky fraction.

    The objective is strictly concave in pi (the log of an affine function), so the
    maximiser in an interval is unique. This is the reference for the RL agent in the
    discrete-time environment; `merton_weights` is its continuous-time approximation.
    """
    res = minimize_scalar(
        lambda p: -expected_log_growth(p, mu, sigma, rf),
        bounds=bounds,
        method="bounded",
        options={"xatol": 1e-10},
    )
    return float(res.x)
