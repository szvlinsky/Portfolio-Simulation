"""Policies: Gaussian-softmax (trainable, analytic gradient) and constant weights (baselines).

Gaussian-softmax policy.  Logit action a ~ N(Theta phi(s), sigma^2 I) in R^n, weights
w = softmax([a, 0]) on the simplex (cash logit fixed to 0, which removes the softmax shift
invariance). Then
    ln pi(a | s) = -|a - Theta phi|^2 / (2 sigma^2) + const,
    grad_Theta ln pi = (a - Theta phi) phi^T / sigma^2.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from portfolio_simulation.rl.env import feature_dim

Array = NDArray[np.float64]


def softmax_weights(logits: Array) -> Array:
    """Map logits (batch, n) to simplex weights (batch, n+1); the last column is cash."""
    z = np.concatenate([logits, np.zeros((logits.shape[0], 1))], axis=1)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def softmax_jacobian(w: Array) -> Array:
    """d softmax_i / d z_j = w_i (delta_ij - w_j) for one weight vector w."""
    return np.diag(w) - np.outer(w, w)


@dataclass
class GaussianSoftmaxPolicy:
    theta: Array  # (n_assets, feature_dim)

    @classmethod
    def zeros(cls, n_assets: int, features: str) -> "GaussianSoftmaxPolicy":
        return cls(np.zeros((n_assets, feature_dim(n_assets, features))))

    def mean_logits(self, phi: Array) -> Array:
        return phi @ self.theta.T

    def weights(self, phi: Array) -> Array:
        """Deterministic action: weights at the mean logits."""
        return softmax_weights(self.mean_logits(phi))

    def sample(self, phi: Array, sigma: float, rng: np.random.Generator) -> tuple[Array, Array]:
        """Draw eps ~ N(0, I) and return (eps, weights of a = mean + sigma eps)."""
        eps = rng.standard_normal((phi.shape[0], self.theta.shape[0]))
        return eps, softmax_weights(self.mean_logits(phi) + sigma * eps)

    def log_prob(self, phi: Array, a: Array, sigma: float) -> Array:
        """ln pi(a|s) up to the additive constant -(n/2) ln(2 pi sigma^2)."""
        return -0.5 * ((a - self.mean_logits(phi)) ** 2).sum(axis=1) / sigma**2

    def grad_log_prob(self, phi: Array, a: Array, sigma: float) -> Array:
        """Per-sample gradient w.r.t. Theta, shape (batch, n, d)."""
        return (a - self.mean_logits(phi))[:, :, None] * phi[:, None, :] / sigma**2


@dataclass
class ConstantWeights:
    """Rebalance to fixed risky weights every period (the rest is cash)."""

    risky: Array

    def weights(self, phi: Array) -> Array:
        w = np.concatenate([self.risky, [1.0 - self.risky.sum()]])
        return np.tile(w, (phi.shape[0], 1))
