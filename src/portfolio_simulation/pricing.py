"""Option pricing: Black-Scholes closed forms and Monte Carlo with variance reduction.

Pricing uses the risk-neutral measure (drift r), unlike the portfolio simulator which
uses the real-world drift. All rates and times are in years.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Estimate:
    """Monte Carlo estimate with its standard error."""

    value: float
    se: float

    def ci95(self) -> tuple[float, float]:
        return self.value - 1.96 * self.se, self.value + 1.96 * self.se


# ---------------------------------------------------------------- closed forms


def _d1_d2(s0: float, k: float, r: float, sigma: float, t: float) -> tuple[float, float]:
    d1 = (np.log(s0 / k) + (r + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
    return float(d1), float(d1 - sigma * np.sqrt(t))


def bs_call(s0: float, k: float, r: float, sigma: float, t: float) -> float:
    """Black-Scholes price of a European call: S0 N(d1) - K e^{-rT} N(d2)."""
    d1, d2 = _d1_d2(s0, k, r, sigma, t)
    return float(s0 * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d2))


def bs_put(s0: float, k: float, r: float, sigma: float, t: float) -> float:
    """European put via put-call parity: P = C - S0 + K e^{-rT}."""
    return bs_call(s0, k, r, sigma, t) - s0 + k * np.exp(-r * t)


def bs_delta(s0: float, k: float, r: float, sigma: float, t: float) -> float:
    """dC/dS0 = N(d1)."""
    return float(norm.cdf(_d1_d2(s0, k, r, sigma, t)[0]))


def bs_vega(s0: float, k: float, r: float, sigma: float, t: float) -> float:
    """dC/dsigma = S0 phi(d1) sqrt(T)."""
    return float(s0 * norm.pdf(_d1_d2(s0, k, r, sigma, t)[0]) * np.sqrt(t))


def geometric_asian_call(s0: float, k: float, r: float, sigma: float, t: float, m: int) -> float:
    """Exact price of a discretely monitored geometric-average Asian call (m equally spaced dates).

    ln G is normal with mean M = ln s0 + (r - sigma^2/2) T (m+1)/(2m) and
    variance V = sigma^2 T (m+1)(2m+1)/(6 m^2); then C = e^{-rT}[e^{M+V/2} N(d1) - K N(d2)].
    """
    mean = np.log(s0) + (r - 0.5 * sigma**2) * t * (m + 1) / (2 * m)
    var = sigma**2 * t * (m + 1) * (2 * m + 1) / (6 * m**2)
    d2 = (mean - np.log(k)) / np.sqrt(var)
    d1 = d2 + np.sqrt(var)
    return float(np.exp(-r * t) * (np.exp(mean + 0.5 * var) * norm.cdf(d1) - k * norm.cdf(d2)))


# ----------------------------------------------------------------- Monte Carlo


def _terminal(s0: float, r: float, sigma: float, t: float, z: Array) -> Array:
    return s0 * np.exp((r - 0.5 * sigma**2) * t + sigma * np.sqrt(t) * z)


def _reduce(y: Array, c: Array | None, c_mean: float | None) -> Estimate:
    """Mean of y, optionally with control variate c of known mean: y - beta (c - E c)."""
    if c is not None and c_mean is not None:
        beta = np.cov(y, c)[0, 1] / np.var(c, ddof=1)
        y = y - beta * (c - c_mean)
    return Estimate(float(y.mean()), float(y.std(ddof=1) / np.sqrt(len(y))))


def mc_european_call(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    t: float,
    n: int,
    rng: np.random.Generator,
    antithetic: bool = True,
    control_variate: bool = True,
) -> Estimate:
    """Monte Carlo price of a European call.

    antithetic: pairs (Z, -Z) are averaged first, giving n/2 independent samples.
    control_variate: e^{-rT} S_T has known mean S0.
    """
    z = rng.standard_normal(n // 2 if antithetic else n)
    disc = np.exp(-r * t)
    payoff = disc * np.maximum(_terminal(s0, r, sigma, t, z) - k, 0.0)
    ctrl = disc * _terminal(s0, r, sigma, t, z)
    if antithetic:
        payoff = 0.5 * (payoff + disc * np.maximum(_terminal(s0, r, sigma, t, -z) - k, 0.0))
        ctrl = 0.5 * (ctrl + disc * _terminal(s0, r, sigma, t, -z))
    return _reduce(payoff, ctrl if control_variate else None, s0)


def mc_asian_call(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    t: float,
    m: int,
    n: int,
    rng: np.random.Generator,
    control_variate: bool = True,
) -> Estimate:
    """Monte Carlo price of an arithmetic-average Asian call (path dependent).

    The control variate is the geometric-average payoff, whose price is known exactly.
    """
    dt = t / m
    z = rng.standard_normal((n, m))
    log_s = np.log(s0) + np.cumsum((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z, axis=1)
    disc = np.exp(-r * t)
    arith = disc * np.maximum(np.exp(log_s).mean(axis=1) - k, 0.0)
    geom = disc * np.maximum(np.exp(log_s.mean(axis=1)) - k, 0.0)
    return _reduce(
        arith, geom if control_variate else None, geometric_asian_call(s0, k, r, sigma, t, m)
    )


# ---------------------------------------------------------------------- Greeks


def mc_delta_pathwise(
    s0: float, k: float, r: float, sigma: float, t: float, n: int, rng: np.random.Generator
) -> Estimate:
    """Pathwise estimator: differentiate the payoff inside the expectation.

    d/dS0 e^{-rT}(S_T - K)^+ = e^{-rT} 1{S_T > K} S_T / S0, since S_T is linear in S0.
    """
    s_t = _terminal(s0, r, sigma, t, rng.standard_normal(n))
    return _reduce(np.exp(-r * t) * (s_t > k) * s_t / s0, None, None)


def mc_vega_pathwise(
    s0: float, k: float, r: float, sigma: float, t: float, n: int, rng: np.random.Generator
) -> Estimate:
    """Pathwise vega: dS_T/dsigma = S_T (sqrt(T) Z - sigma T)."""
    z = rng.standard_normal(n)
    s_t = _terminal(s0, r, sigma, t, z)
    return _reduce(np.exp(-r * t) * (s_t > k) * s_t * (np.sqrt(t) * z - sigma * t), None, None)


def mc_delta_finite_difference(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    t: float,
    n: int,
    rng: np.random.Generator,
    h: float = 0.01,
) -> Estimate:
    """Central difference (C(S0+h) - C(S0-h)) / 2h with common random numbers.

    The same Z is used for both prices; without it the variance would blow up like 1/h^2.
    """
    z = rng.standard_normal(n)
    disc = np.exp(-r * t)
    up = disc * np.maximum(_terminal(s0 + h, r, sigma, t, z) - k, 0.0)
    down = disc * np.maximum(_terminal(s0 - h, r, sigma, t, z) - k, 0.0)
    return _reduce((up - down) / (2 * h), None, None)
