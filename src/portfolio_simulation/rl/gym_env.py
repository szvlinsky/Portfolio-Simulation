"""Optional Gymnasium wrapper (one episode at a time). Requires `gymnasium` (extra: `gym`)."""

import numpy as np

from portfolio_simulation.rl.env import EnvConfig, PortfolioEnv, SimulatedMarket, feature_dim
from portfolio_simulation.rl.policy import softmax_weights


def make_gym_env(market: SimulatedMarket, cfg: EnvConfig, seed: int = 0):
    """Return a `gymnasium.Env`; the action is the vector of logits (cash logit fixed to 0)."""
    import gymnasium as gym
    from gymnasium import spaces

    single = EnvConfig(**{**cfg.__dict__, "batch": 1})
    d = feature_dim(market.n_assets, single.features)

    class PortfolioGymEnv(gym.Env):
        def __init__(self) -> None:
            self.env = PortfolioEnv(market, single, np.random.default_rng(seed))
            self.observation_space = spaces.Box(-np.inf, np.inf, shape=(d,), dtype=np.float64)
            self.action_space = spaces.Box(-5.0, 5.0, shape=(market.n_assets,), dtype=np.float64)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            if seed is not None:
                self.env.rng = np.random.default_rng(seed)
            return self.env.reset()[0], {}

        def step(self, action):
            w = softmax_weights(np.asarray(action, dtype=float)[None, :])
            phi, reward, done = self.env.step(w)
            return phi[0], float(reward[0]), False, done, {}

    return PortfolioGymEnv()
