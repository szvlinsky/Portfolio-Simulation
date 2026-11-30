"""Finite MDPs: the Bellman optimality operator is a gamma-contraction (Banach fixed point).

For T V (s) = max_a [ R(a, s) + gamma sum_s' P(a, s, s') V(s') ] one has
    ||T V - T U||_inf <= gamma ||V - U||_inf,
so T has a unique fixed point V* and value iteration V_{k+1} = T V_k converges geometrically:
    ||V_k - V*||_inf <= gamma^k ||V_0 - V*||_inf.
"""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def random_mdp(n_states: int, n_actions: int, rng: np.random.Generator) -> tuple[Array, Array]:
    """Random transition kernel P (A, S, S) with rows on the simplex and rewards R (A, S)."""
    p = rng.random((n_actions, n_states, n_states))
    return p / p.sum(axis=2, keepdims=True), rng.standard_normal((n_actions, n_states))


def bellman_operator(p: Array, r: Array, gamma: float, v: Array) -> Array:
    """(T V)(s) = max_a [R(a, s) + gamma * sum_s' P(a, s, s') V(s')]."""
    return (r + gamma * p @ v).max(axis=0)


def value_iteration(
    p: Array, r: Array, gamma: float, tol: float = 1e-10, max_iter: int = 10_000
) -> tuple[Array, list[float]]:
    """Iterate T from V = 0. Returns (V*, sup-norm increments ||V_{k+1} - V_k||)."""
    v = np.zeros(p.shape[1])
    increments: list[float] = []
    for _ in range(max_iter):
        v_new = bellman_operator(p, r, gamma, v)
        increments.append(float(np.abs(v_new - v).max()))
        v = v_new
        if increments[-1] < tol:
            break
    return v, increments
