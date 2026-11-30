import numpy as np
import pytest

from portfolio_simulation import benchmarks as bm

COV = np.array([[4e-4, 1e-4], [1e-4, 9e-4]])


def test_min_variance_weights_sum_to_one_and_beat_perturbations():
    w = bm.min_variance_weights(COV)
    assert w.sum() == pytest.approx(1.0)
    base = w @ COV @ w
    for d in (np.array([0.01, -0.01]), np.array([-0.02, 0.02])):
        assert (w + d) @ COV @ (w + d) > base  # Lagrange condition: w is the minimiser


def test_merton_single_asset_closed_form():
    mu, sigma, gamma = 3e-4, 0.02, 2.0
    w = bm.merton_weights(np.array([mu]), np.array([[sigma**2]]), 0.0, gamma)
    assert w[0] == pytest.approx(mu / (gamma * sigma**2))


def test_long_only_markowitz_matches_clipped_merton_for_one_asset():
    mu, var = 8 / 100 / 252, 4e-4
    w = bm.markowitz_long_only(np.array([mu]), np.array([[var]]))
    assert w[0] == pytest.approx(min(mu / var, 1.0), abs=1e-6)
    assert bm.markowitz_long_only(np.array([-mu]), np.array([[var]]))[0] == pytest.approx(
        0.0, abs=1e-8
    )


def test_long_only_markowitz_satisfies_constraints():
    w = bm.markowitz_long_only(np.array([3e-4, 1e-4]), COV, gamma=3.0)
    assert (w >= -1e-9).all() and w.sum() <= 1 + 1e-9


def test_expected_log_growth_is_concave_with_interior_maximum():
    mu, sigma = 8 / 100 / 252, 0.02
    grid = np.linspace(0, 2, 41)
    f = np.array([bm.expected_log_growth(p, mu, sigma) for p in grid])
    assert (np.diff(f, 2) < 0).all()  # strictly concave
    assert f.argmax() not in (0, len(grid) - 1)


def test_numeric_optimum_agrees_with_merton_closed_form():
    mu, sigma = 8 / 100 / 252, 0.02
    numeric = bm.optimal_fraction_numeric(mu, sigma, 0.0, (0.0, 3.0))
    closed = bm.merton_weights(np.array([mu]), np.array([[sigma**2]]), 0.0)[0]
    assert numeric == pytest.approx(closed, rel=1e-2)  # continuous-time approximation


def test_quadrature_matches_monte_carlo():
    mu, sigma, pi = 3e-4, 0.02, 0.8
    r = (mu - 0.5 * sigma**2) + sigma * np.random.default_rng(0).standard_normal(2_000_000)
    samples = np.log(1 + pi * (np.exp(r) - 1))
    se = samples.std(ddof=1) / np.sqrt(len(samples))
    assert abs(bm.expected_log_growth(pi, mu, sigma) - samples.mean()) < 4 * se
