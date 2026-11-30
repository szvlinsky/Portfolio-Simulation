"""Evaluation: simulated episodes, replay on historical returns, walk-forward backtest."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from portfolio_simulation.benchmarks import equal_weights, markowitz_long_only
from portfolio_simulation.rl.env import (
    EnvConfig,
    PortfolioEnv,
    SimulatedMarket,
    make_features,
    portfolio_step,
)
from portfolio_simulation.rl.policy import ConstantWeights
from portfolio_simulation.rl.reinforce import ReinforceConfig, train_reinforce
from portfolio_simulation.simulation import calibrate

Array = NDArray[np.float64]
TRADING_DAYS = 252


class Policy(Protocol):
    def weights(self, phi: Array) -> Array: ...


def performance_metrics(log_growth: Array, turnover: Array | None = None) -> dict[str, float]:
    """Summary of a daily net log-growth series."""
    g = np.asarray(log_growth, dtype=float)
    wealth = np.exp(np.cumsum(g))
    drawdown = 1.0 - wealth / np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    std = g.std(ddof=1) if len(g) > 1 else float("nan")
    out = {
        "mean_log_growth_daily": float(g.mean()),
        "ann_log_return": float(g.mean() * TRADING_DAYS),
        "ann_vol": float(std * np.sqrt(TRADING_DAYS)),
        "sharpe": float(g.mean() / std * np.sqrt(TRADING_DAYS)) if std > 0 else float("nan"),
        "max_drawdown": float(drawdown.max()),
        "final_wealth": float(wealth[-1]),
    }
    if turnover is not None:
        out["avg_daily_turnover"] = float(np.mean(turnover))
    return out


def simulate_policy(
    policy: Policy, market: SimulatedMarket, env_cfg: EnvConfig, seed: int = 123
) -> dict[str, float]:
    """Mean net log growth per period over simulated episodes (deterministic policy)."""
    rng = np.random.default_rng(seed)
    env = PortfolioEnv(market, env_cfg, rng)
    phi, done, total, steps = env.reset(), False, np.zeros(env_cfg.batch), 0
    while not done:
        phi, reward, done = env.step(policy.weights(phi))
        total += reward
        steps += 1
    per_step = total / steps
    return {
        "mean_log_growth": float(per_step.mean()),
        "se": float(per_step.std(ddof=1) / np.sqrt(len(per_step))),
    }


def replay(
    policy: Policy, log_returns: Array, history: Array, vol: Array, env_cfg: EnvConfig
) -> tuple[Array, Array]:
    """Run a policy on realised log-returns. `history` (>= window rows) precedes the test period.

    Returns (net log growth per day, turnover per day).
    """
    n = log_returns.shape[1]
    w = np.full((1, n + 1), 1.0 / (n + 1))
    hist = history[-env_cfg.window :][None, :, :]
    growth, turnover = [], []
    for r in log_returns:
        phi = make_features(w, hist, vol, env_cfg.features)
        w_new = policy.weights(phi)
        turnover.append(float(np.abs(w_new - w).sum()))
        reward, w = portfolio_step(w, w_new, r[None, :], env_cfg.rf, env_cfg.cost)
        growth.append(float(reward[0]))
        hist = np.concatenate([hist[:, 1:], r[None, None, :]], axis=1)
    return np.array(growth), np.array(turnover)


@dataclass(frozen=True)
class WalkForwardConfig:
    train_window: int = 500
    test_window: int = 63
    mu_shrinkage: float = 0.5  # lambda: mu_used = lambda mu_hat + (1 - lambda) mean(mu_hat)
    gamma_risk: float = 1.0  # risk aversion of the Markowitz baseline (1 = log utility)
    max_folds: int | None = None


def shrink_mu(mu: Array, lam: float) -> Array:
    """Shrink estimated drifts towards their cross-sectional mean (reduces estimation noise)."""
    return lam * mu + (1.0 - lam) * mu.mean()


def walk_forward(
    log_returns: Array,
    env_cfg: EnvConfig,
    rl_cfg: ReinforceConfig,
    wf_cfg: WalkForwardConfig,
) -> dict:
    """Rolling out-of-sample test: calibrate + train on a window, trade the next block.

    Returns per-strategy out-of-sample daily log growth series and fold boundaries.
    """
    n = log_returns.shape[1]
    series: dict[str, list[Array]] = {"rl": [], "markowitz": [], "equal_weight": []}
    turns: dict[str, list[Array]] = {k: [] for k in series}
    folds = []
    start = 0
    while start + wf_cfg.train_window + wf_cfg.test_window <= len(log_returns):
        if wf_cfg.max_folds is not None and len(folds) >= wf_cfg.max_folds:
            break
        train = log_returns[start : start + wf_cfg.train_window]
        test = log_returns[
            start + wf_cfg.train_window : start + wf_cfg.train_window + wf_cfg.test_window
        ]
        mu, cov = calibrate(train)
        mu = shrink_mu(mu, wf_cfg.mu_shrinkage)
        market = SimulatedMarket(mu, cov)
        policy, _ = train_reinforce(market, env_cfg, rl_cfg)
        strategies = {
            "rl": policy,
            "markowitz": ConstantWeights(
                markowitz_long_only(mu, cov, env_cfg.rf, wf_cfg.gamma_risk)
            ),
            "equal_weight": ConstantWeights(equal_weights(n)),
        }
        for name, pol in strategies.items():
            g, t = replay(pol, test, train, market.vol, env_cfg)
            series[name].append(g)
            turns[name].append(t)
        folds.append({"train_start": start, "test_start": start + wf_cfg.train_window})
        start += wf_cfg.test_window
    return {
        "folds": folds,
        "growth": {k: np.concatenate(v) for k, v in series.items() if v},
        "turnover": {k: np.concatenate(v) for k, v in turns.items() if v},
    }
