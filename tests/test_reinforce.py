import numpy as np
import pytest

from portfolio_simulation.benchmarks import optimal_fraction_numeric
from portfolio_simulation.rl.env import EnvConfig, SimulatedMarket
from portfolio_simulation.rl.reinforce import ReinforceConfig, step_size, train_reinforce

MU, SIGMA = 0.08 / 252, 0.02
MARKET = SimulatedMarket(np.array([MU]), np.array([[SIGMA**2]]))


def _learned_fraction(**kw):
    env_cfg = EnvConfig(cost=0.0, features="bias", horizon=16, batch=kw.pop("batch", 1024))
    policy, history = train_reinforce(MARKET, env_cfg, ReinforceConfig(**kw))
    return float(policy.weights(np.ones((1, 1)))[0, 0]), history


def test_step_sizes_satisfy_robbins_monro():
    cfg = ReinforceConfig()
    a = np.array([step_size(cfg, t) for t in range(200_000)])
    assert (np.diff(a) < 0).all()
    assert a.sum() > 1.5 * a[:50_000].sum()  # sum alpha_t keeps growing (diverges like t^(1-kappa))
    sq = a**2
    assert sq[50_000:].sum() < 0.1 * sq.sum()  # sum alpha_t^2 has a vanishing tail (converges)
    assert 0.5 < cfg.lr_kappa <= 1.0  # required for sum of squares to converge


def test_training_is_deterministic_for_a_seed():
    a, _ = _learned_fraction(iterations=5, batch=64, seed=3)
    b, _ = _learned_fraction(iterations=5, batch=64, seed=3)
    assert a == b


def test_training_moves_towards_the_optimum_quickly():
    target = optimal_fraction_numeric(MU, SIGMA, 0.0, (0.0, 1.0))
    start = 0.5  # zero logits -> equal split between risky asset and cash
    w, _ = _learned_fraction(iterations=150, batch=512, lr=1.0, seed=1)
    assert abs(w - target) < abs(start - target)


@pytest.mark.slow
def test_agent_recovers_the_optimal_log_utility_fraction():
    target = optimal_fraction_numeric(MU, SIGMA, 0.0, (0.0, 1.0))  # ~0.794 (Merton: 0.7937)
    w, _ = _learned_fraction(iterations=600, batch=1024, lr=1.0, seed=1)
    assert abs(w - target) < 0.05


@pytest.mark.slow
def test_reference_baseline_beats_leave_one_out_at_equal_budget():
    """Market noise (~1e-2) swamps the signal (~1e-5); the common-shock baseline removes it."""
    target = optimal_fraction_numeric(MU, SIGMA, 0.0, (0.0, 1.0))
    kw = {"iterations": 300, "batch": 1024, "lr": 1.0, "seed": 1}
    w_ref, _ = _learned_fraction(baseline="reference", **kw)
    w_loo, _ = _learned_fraction(baseline="loo", **kw)
    assert abs(w_ref - target) < abs(w_loo - target)
