"""REINFORCE with a leave-one-out baseline and Robbins-Monro step sizes.

Policy gradient theorem (finite horizon, discount gamma):
    grad J(Theta) = E[ sum_t grad ln pi(a_t|s_t) * (G_t - b_t) ],  G_t = sum_{k>=t} gamma^{k-t} r_k.
Subtracting any b_t independent of the exploration noise eps_t leaves the gradient unbiased
because E[eps_t phi b_t] = E[eps_t] E[phi b_t] = 0 (equivalently E[grad ln pi] = 0).
Two baselines are implemented:
  "loo"       -- mean of G_t over the *other* episodes in the batch (leave-one-out);
  "reference" -- the return G^ref_t of a reference trajectory that plays the *mean* action
                 under the *same market shocks*. It depends only on the market and theta, not on
                 eps, so it is valid; it removes the first-order market noise that otherwise
                 drowns the signal (edge ~1e-5 per step vs. market noise ~1e-2); exploration
                 noise remains. Leave-one-out is then applied to the remaining difference.
Advantages are divided by their standard deviation, a positive rescaling that changes only the
step size, not the direction.
Step sizes alpha_t = lr / (1 + t / tau)^kappa with kappa in (1/2, 1] satisfy
sum alpha_t = inf and sum alpha_t^2 < inf (Robbins-Monro).
"""

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from portfolio_simulation.rl.env import EnvConfig, PortfolioEnv, SimulatedMarket
from portfolio_simulation.rl.policy import GaussianSoftmaxPolicy

Array = NDArray[np.float64]


@dataclass(frozen=True)
class ReinforceConfig:
    iterations: int = 300
    gamma: float = 0.95
    sigma: float = 0.2  # exploration noise of the logits
    lr: float = 0.5
    lr_tau: float = 100.0
    lr_kappa: float = 0.6
    optimizer: str = "sgd"  # "sgd" or "adam"
    baseline: str = "reference"  # "reference" or "loo"
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def discounted_returns(rewards: Array, gamma: float) -> Array:
    """G_t = r_t + gamma G_{t+1}, rewards shape (T, B)."""
    g = np.zeros_like(rewards)
    running = np.zeros(rewards.shape[1])
    for t in range(rewards.shape[0] - 1, -1, -1):
        running = rewards[t] + gamma * running
        g[t] = running
    return g


def leave_one_out_advantage(g: Array) -> Array:
    """A_{t,b} = G_{t,b} - mean_{b' != b} G_{t,b'}, for G shape (T, B)."""
    b = g.shape[1]
    return g - (g.sum(axis=1, keepdims=True) - g) / (b - 1)


def policy_gradient(phi: Array, eps: Array, adv: Array, sigma: float) -> Array:
    """Monte Carlo estimate of grad J: mean_{t,b} A_{t,b} * eps_{t,b} phi_{t,b}^T / sigma.

    Uses (a - Theta phi)/sigma^2 = eps/sigma. Shapes: phi (T,B,d), eps (T,B,n), adv (T,B).
    """
    return np.einsum("tb,tbn,tbd->nd", adv, eps, phi) / (sigma * adv.size)


def step_size(cfg: ReinforceConfig, it: int) -> float:
    return cfg.lr / (1.0 + it / cfg.lr_tau) ** cfg.lr_kappa


def estimate_gradient(
    policy: GaussianSoftmaxPolicy,
    env: PortfolioEnv,
    env_ref: PortfolioEnv,
    cfg: ReinforceConfig,
    rng: np.random.Generator,
) -> tuple[Array, Array]:
    """Roll out one batch of episodes and return (gradient estimate, rewards (T, B))."""
    phi_t, eps_t, rew_t, ref_t = [], [], [], []
    phi = env.reset()
    env_ref.reset()
    env_ref.w, env_ref.hist = env.w.copy(), env.hist.copy()  # same start as the real episodes
    phi_ref = env_ref.step_features()
    done = False
    while not done:
        eps, w = policy.sample(phi, cfg.sigma, rng)
        phi_t.append(phi)
        eps_t.append(eps)
        phi, reward, done = env.step(w)
        rew_t.append(reward)
        if cfg.baseline == "reference":
            phi_ref, ref_reward, _ = env_ref.step(policy.weights(phi_ref), env.last_log_ret)
            ref_t.append(ref_reward)
    rewards = np.stack(rew_t)
    g = discounted_returns(rewards, cfg.gamma)
    if cfg.baseline == "reference":
        g = g - discounted_returns(np.stack(ref_t), cfg.gamma)
    elif cfg.baseline != "loo":
        raise ValueError(f"unknown baseline {cfg.baseline!r}")
    adv = leave_one_out_advantage(g)
    adv = adv / (adv.std() + 1e-12)
    return policy_gradient(np.stack(phi_t), np.stack(eps_t), adv, cfg.sigma), rewards


def train_reinforce(
    market: SimulatedMarket,
    env_cfg: EnvConfig,
    cfg: ReinforceConfig,
    callback: Callable[[int, dict], None] | None = None,
) -> tuple[GaussianSoftmaxPolicy, list[dict]]:
    """Train a Gaussian-softmax policy on simulated episodes. Returns (policy, history).

    Each history record holds scalars plus a copy of `theta` (iteration snapshot).
    """
    rng = np.random.default_rng(cfg.seed)
    env = PortfolioEnv(market, env_cfg, rng)
    env_ref = PortfolioEnv(market, env_cfg, rng)
    policy = GaussianSoftmaxPolicy.zeros(market.n_assets, env_cfg.features)
    history: list[dict] = []
    m = np.zeros_like(policy.theta)
    v = np.zeros_like(policy.theta)

    for it in range(cfg.iterations):
        grad, rewards = estimate_gradient(policy, env, env_ref, cfg, rng)
        lr = step_size(cfg, it)
        if cfg.optimizer == "adam":
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad**2
            m_hat, v_hat = m / (1 - 0.9 ** (it + 1)), v / (1 - 0.999 ** (it + 1))
            policy.theta += lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        elif cfg.optimizer == "sgd":
            policy.theta += lr * grad
        else:
            raise ValueError(f"unknown optimizer {cfg.optimizer!r}")

        record = {
            "mean_reward": float(rewards.mean()),
            "grad_norm": float(np.linalg.norm(grad)),
            "lr": lr,
            "theta_norm": float(np.linalg.norm(policy.theta)),
            "theta": policy.theta.copy(),
        }
        history.append(record)
        if callback is not None:
            callback(it, record)
    return policy, history
