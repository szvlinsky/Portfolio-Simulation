import numpy as np
import pytest

from portfolio_simulation.rl.env import (
    EnvConfig,
    PortfolioEnv,
    SimulatedMarket,
    feature_dim,
    make_features,
    portfolio_step,
)
from portfolio_simulation.rl.evaluate import performance_metrics, replay, shrink_mu, simulate_policy
from portfolio_simulation.rl.policy import ConstantWeights

MARKET = SimulatedMarket(np.array([3e-4, 2e-4]), np.array([[4e-4, 1e-4], [1e-4, 9e-4]]))


def test_portfolio_step_zero_cost_log_growth_and_weight_drift():
    w = np.array([[0.5, 0.3, 0.2]])
    r = np.array([[0.01, -0.02]])
    reward, w_new = portfolio_step(w, w, r, rf=0.0, cost=0.0)
    gross = np.array([np.exp(0.01), np.exp(-0.02), 1.0])
    assert reward[0] == pytest.approx(np.log(w[0] @ gross))
    assert w_new.sum() == pytest.approx(1.0)
    assert np.allclose(w_new[0], w[0] * gross / (w[0] @ gross))


def test_transaction_cost_is_charged_on_turnover():
    r = np.zeros((1, 2))
    w_old, w_new = np.array([[1 / 3, 1 / 3, 1 / 3]]), np.array([[1.0, 0.0, 0.0]])
    reward, _ = portfolio_step(w_old, w_new, r, rf=0.0, cost=0.01)
    assert reward[0] == pytest.approx(np.log(1 - 0.01 * (2 / 3 + 1 / 3 + 1 / 3)))


@pytest.mark.parametrize("features", ["bias", "weights", "full"])
def test_env_shapes(features):
    cfg = EnvConfig(features=features, batch=7, horizon=5, window=4)
    env = PortfolioEnv(MARKET, cfg, np.random.default_rng(0))
    phi, done, steps = env.reset(), False, 0
    assert phi.shape == (7, feature_dim(2, features))
    while not done:
        phi, reward, done = env.step(np.full((7, 3), 1 / 3))
        assert reward.shape == (7,) and np.isfinite(reward).all()
        steps += 1
    assert steps == 5


def test_unknown_feature_set_raises():
    with pytest.raises(ValueError):
        make_features(np.full((1, 3), 1 / 3), np.zeros((1, 4, 2)), np.ones(2), "nope")


def test_env_is_reproducible_given_seed():
    def run():
        env = PortfolioEnv(MARKET, EnvConfig(batch=4, horizon=3), np.random.default_rng(9))
        env.reset()
        return env.step(np.full((4, 3), 1 / 3))[1]

    assert np.array_equal(run(), run())


def test_replay_matches_manual_computation_without_costs():
    cfg = EnvConfig(cost=0.0, features="bias")
    lr = np.array([[0.01, 0.0], [-0.01, 0.02]])
    g, turn = replay(ConstantWeights(np.array([0.5, 0.5])), lr, np.zeros((20, 2)), np.ones(2), cfg)
    # day 1 starts from 1/3 each (initial state) -> rebalance costs nothing here
    assert g[0] == pytest.approx(np.log(0.5 * np.exp(0.01) + 0.5 * 1.0))
    assert turn[0] == pytest.approx(1 / 6 + 1 / 6 + 1 / 3)  # |0.5-1/3| + |0.5-1/3| + |0-1/3|


def test_simulate_policy_prefers_the_better_constant_portfolio_in_a_trending_market():
    market = SimulatedMarket(np.array([2e-3, -2e-3]), np.diag([1e-4, 1e-4]))
    cfg = EnvConfig(cost=0.0, features="bias", batch=256, horizon=20)
    good = simulate_policy(ConstantWeights(np.array([1.0, 0.0])), market, cfg)["mean_log_growth"]
    bad = simulate_policy(ConstantWeights(np.array([0.0, 1.0])), market, cfg)["mean_log_growth"]
    assert good > bad


def test_performance_metrics_known_series():
    g = np.log(np.array([1.1, 0.9, 1.2]))
    m = performance_metrics(g)
    assert m["final_wealth"] == pytest.approx(1.1 * 0.9 * 1.2)
    assert m["max_drawdown"] == pytest.approx(0.1)


def test_shrinkage_endpoints():
    mu = np.array([1.0, 3.0])
    assert np.allclose(shrink_mu(mu, 1.0), mu)
    assert np.allclose(shrink_mu(mu, 0.0), [2.0, 2.0])
