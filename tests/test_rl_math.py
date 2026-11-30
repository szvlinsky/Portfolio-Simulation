"""Mathematical properties underlying the RL part: gradients, baselines, contraction."""

import numpy as np
import pytest

from portfolio_simulation.rl import mdp
from portfolio_simulation.rl.policy import (
    GaussianSoftmaxPolicy,
    softmax_jacobian,
    softmax_weights,
)
from portfolio_simulation.rl.reinforce import discounted_returns, leave_one_out_advantage


def test_softmax_weights_are_on_the_simplex():
    w = softmax_weights(np.random.default_rng(0).normal(size=(50, 3)) * 5)
    assert w.shape == (50, 4)
    assert (w > 0).all() and np.allclose(w.sum(axis=1), 1.0)


def test_softmax_jacobian_matches_finite_differences():
    z = np.array([0.3, -1.2, 0.8])
    jac = softmax_jacobian(softmax_weights(z[None, :])[0])[
        :, :3
    ]  # d w_i / d z_j, j over risky logits
    h = 1e-6
    for j in range(3):
        e = np.zeros(3)
        e[j] = h
        fd = (softmax_weights((z + e)[None, :])[0] - softmax_weights((z - e)[None, :])[0]) / (2 * h)
        assert np.allclose(jac[:, j], fd, atol=1e-8)


def test_grad_log_prob_matches_finite_differences():
    rng = np.random.default_rng(1)
    policy = GaussianSoftmaxPolicy(rng.normal(size=(2, 3)))
    phi, a, sigma = rng.normal(size=(1, 3)), rng.normal(size=(1, 2)), 0.3
    grad = policy.grad_log_prob(phi, a, sigma)[0]
    h, fd = 1e-6, np.zeros((2, 3))
    for i in range(2):
        for j in range(3):
            up, down = (
                GaussianSoftmaxPolicy(policy.theta.copy()),
                GaussianSoftmaxPolicy(policy.theta.copy()),
            )
            up.theta[i, j] += h
            down.theta[i, j] -= h
            fd[i, j] = (up.log_prob(phi, a, sigma) - down.log_prob(phi, a, sigma))[0] / (2 * h)
    assert np.allclose(grad, fd, atol=1e-6)


def test_central_difference_error_is_second_order():
    f, x = np.sin, 0.7
    errors = [abs((f(x + h) - f(x - h)) / (2 * h) - np.cos(x)) for h in (1e-1, 5e-2, 2.5e-2)]
    assert errors[0] / errors[1] == pytest.approx(4, rel=0.1)  # error ~ h^2 (Taylor)
    assert errors[1] / errors[2] == pytest.approx(4, rel=0.1)


def test_score_function_is_zero_mean_so_baselines_are_unbiased():
    rng = np.random.default_rng(2)
    policy = GaussianSoftmaxPolicy(rng.normal(size=(2, 3)))
    phi = np.tile(rng.normal(size=(1, 3)), (400_000, 1))
    sigma = 0.25
    a = policy.mean_logits(phi) + sigma * rng.standard_normal((len(phi), 2))
    assert np.abs(policy.grad_log_prob(phi, a, sigma).mean(axis=0)).max() < 0.02


def test_policy_gradient_matches_exact_gradient_for_quadratic_reward():
    """E[f(a)] with f = -|a - a*|^2 has exact gradient -2 (mu - a*) phi^T w.r.t. Theta."""
    rng = np.random.default_rng(3)
    theta, a_star, sigma = rng.normal(size=(2, 3)), np.array([0.5, -0.4]), 0.5
    policy = GaussianSoftmaxPolicy(theta)
    phi = np.tile(rng.normal(size=(1, 3)), (1_000_000, 1))
    eps = rng.standard_normal((len(phi), 2))
    a = policy.mean_logits(phi) + sigma * eps
    reward = -((a - a_star) ** 2).sum(axis=1)
    estimate = np.einsum("b,bn,bd->nd", reward - reward.mean(), eps, phi) / (sigma * len(phi))
    exact = -2 * np.outer(policy.mean_logits(phi[:1])[0] - a_star, phi[0])
    assert np.allclose(estimate, exact, atol=0.05)


def test_discounted_returns_and_leave_one_out():
    r = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
    g = discounted_returns(r, 0.5)
    assert np.allclose(g[:, 0], [1.75, 1.5, 1.0])
    adv = leave_one_out_advantage(np.array([[1.0, 3.0, 5.0]]))
    assert np.allclose(adv, [[1 - 4, 3 - 3, 5 - 2]])


@pytest.mark.parametrize("seed", range(5))
def test_bellman_operator_is_a_gamma_contraction(seed):
    rng = np.random.default_rng(seed)
    p, r = mdp.random_mdp(8, 3, rng)
    gamma = 0.9
    v, u = rng.normal(size=8) * 10, rng.normal(size=8) * 10
    lhs = np.abs(mdp.bellman_operator(p, r, gamma, v) - mdp.bellman_operator(p, r, gamma, u)).max()
    assert lhs <= gamma * np.abs(v - u).max() + 1e-12


def test_value_iteration_converges_geometrically_to_the_fixed_point():
    p, r = mdp.random_mdp(6, 2, np.random.default_rng(0))
    gamma = 0.8
    v_star, increments = mdp.value_iteration(p, r, gamma)
    assert np.allclose(mdp.bellman_operator(p, r, gamma, v_star), v_star, atol=1e-9)
    ratios = np.array(increments[1:]) / np.array(increments[:-1])
    assert (ratios[:20] <= gamma + 1e-9).all()
