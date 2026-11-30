"""Portfolio allocation environment: vectorised over a batch of independent episodes.

State s_t   : current (drifted) weights and a window of recent log-returns.
Action w_t  : target weights over n risky assets and cash, a point of the simplex.
Reward r_t  : ln(1 - c ||w_t - w_{t-}||_1) + ln(w_t . gross_t)  -- net log growth of wealth.
Maximising E[sum_t r_t] is the Kelly / log-utility criterion.

The API mirrors Gymnasium (reset/step) but works on batches; `gym_env.py` wraps one episode.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from portfolio_simulation.simulation import sample_log_returns

Array = NDArray[np.float64]
FEATURE_SETS = ("bias", "weights", "full")


@dataclass(frozen=True)
class EnvConfig:
    """Environment settings shared by training, evaluation and replay."""

    cost: float = 0.001  # proportional transaction cost per unit of turnover
    rf: float = 0.0  # per-period log risk-free rate (cash growth)
    window: int = 20  # length of the return window used for momentum features
    features: str = "weights"  # one of FEATURE_SETS
    horizon: int = 63  # episode length in periods
    batch: int = 1024  # number of parallel episodes


@dataclass(frozen=True)
class SimulatedMarket:
    """GBM market: i.i.d. correlated log-returns from `simulation.sample_log_returns`."""

    mu: Array
    cov: Array

    @property
    def n_assets(self) -> int:
        return len(self.mu)

    @property
    def vol(self) -> Array:
        return np.sqrt(np.diag(self.cov))

    def draw(self, size: tuple[int, ...], rng: np.random.Generator) -> Array:
        return sample_log_returns(self.mu, self.cov, size, rng)


def feature_dim(n_assets: int, features: str) -> int:
    if features == "bias":
        return 1
    if features == "weights":
        return 1 + n_assets
    if features == "full":
        return 1 + 2 * n_assets
    raise ValueError(f"unknown feature set {features!r}, expected one of {FEATURE_SETS}")


def make_features(w_drift: Array, hist: Array, vol: Array, features: str) -> Array:
    """phi(s): bias, risky weights, and window-mean returns in units of volatility.

    The momentum feature is (mean of the window) / sigma * sqrt(L), roughly O(1) under the model.
    """
    batch = w_drift.shape[0]
    parts = [np.ones((batch, 1))]
    if features in ("weights", "full"):
        parts.append(w_drift[:, :-1])
    if features == "full":
        parts.append(hist.mean(axis=1) / vol * np.sqrt(hist.shape[1]))
    if features not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {features!r}, expected one of {FEATURE_SETS}")
    return np.concatenate(parts, axis=1)


def portfolio_step(
    w_prev: Array, w_new: Array, log_ret: Array, rf: float, cost: float
) -> tuple[Array, Array]:
    """One rebalancing step. Returns (reward, drifted weights after the market move)."""
    gross = np.concatenate([np.exp(log_ret), np.full((log_ret.shape[0], 1), np.exp(rf))], axis=1)
    growth = (w_new * gross).sum(axis=1)
    turnover = np.abs(w_new - w_prev).sum(axis=1)
    reward = np.log(np.maximum(1.0 - cost * turnover, 1e-12)) + np.log(np.maximum(growth, 1e-12))
    return reward, w_new * gross / np.maximum(growth, 1e-12)[:, None]


class PortfolioEnv:
    """Batched environment on a `SimulatedMarket`."""

    def __init__(self, market: SimulatedMarket, cfg: EnvConfig, rng: np.random.Generator):
        self.market, self.cfg, self.rng = market, cfg, rng
        self.w = np.empty(0)
        self.hist = np.empty(0)
        self.last_log_ret = np.empty(0)
        self.t = 0

    @property
    def n_assets(self) -> int:
        return self.market.n_assets

    def reset(self) -> Array:
        n, b = self.n_assets, self.cfg.batch
        self.w = np.full((b, n + 1), 1.0 / (n + 1))
        self.hist = self.market.draw((b, self.cfg.window), self.rng)
        self.t = 0
        return make_features(self.w, self.hist, self.market.vol, self.cfg.features)

    def step_features(self) -> Array:
        """Features of the current state (used after copying state into a reference env)."""
        return make_features(self.w, self.hist, self.market.vol, self.cfg.features)

    def step(self, w_new: Array, log_ret: Array | None = None) -> tuple[Array, Array, bool]:
        """Advance one period. Pass `log_ret` to drive the env with given market shocks."""
        if log_ret is None:
            log_ret = self.market.draw((self.cfg.batch,), self.rng)
        self.last_log_ret = log_ret
        reward, self.w = portfolio_step(self.w, w_new, log_ret, self.cfg.rf, self.cfg.cost)
        self.hist = np.concatenate([self.hist[:, 1:], log_ret[:, None, :]], axis=1)
        self.t += 1
        phi = make_features(self.w, self.hist, self.market.vol, self.cfg.features)
        return phi, reward, self.t >= self.cfg.horizon
