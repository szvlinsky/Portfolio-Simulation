import numpy as np
import pytest

from portfolio_simulation import pricing as pr

P = {"s0": 100.0, "k": 105.0, "r": 0.03, "sigma": 0.25, "t": 0.5}


def test_put_call_parity():
    c, p = pr.bs_call(**P), pr.bs_put(**P)
    assert c - p == pytest.approx(P["s0"] - P["k"] * np.exp(-P["r"] * P["t"]))


def test_bs_delta_and_vega_match_finite_differences():
    h = 1e-4
    delta = (pr.bs_call(**{**P, "s0": P["s0"] + h}) - pr.bs_call(**{**P, "s0": P["s0"] - h})) / (
        2 * h
    )
    vega = (
        pr.bs_call(**{**P, "sigma": P["sigma"] + h}) - pr.bs_call(**{**P, "sigma": P["sigma"] - h})
    ) / (2 * h)
    assert pr.bs_delta(**P) == pytest.approx(delta, rel=1e-6)
    assert pr.bs_vega(**P) == pytest.approx(vega, rel=1e-6)


@pytest.mark.parametrize("antithetic,control", [(False, False), (True, False), (True, True)])
def test_mc_european_matches_black_scholes(antithetic, control):
    est = pr.mc_european_call(
        **P, n=200_000, rng=np.random.default_rng(1), antithetic=antithetic, control_variate=control
    )
    assert abs(est.value - pr.bs_call(**P)) < 4 * est.se


def test_variance_reduction_reduces_standard_error():
    plain = pr.mc_european_call(
        **P, n=100_000, rng=np.random.default_rng(2), antithetic=False, control_variate=False
    )
    reduced = pr.mc_european_call(**P, n=100_000, rng=np.random.default_rng(2))
    assert reduced.se < 0.5 * plain.se


def test_geometric_asian_closed_form_matches_mc():
    m, n = 20, 200_000
    rng = np.random.default_rng(3)
    dt = P["t"] / m
    z = rng.standard_normal((n, m))
    log_s = np.log(P["s0"]) + np.cumsum(
        (P["r"] - 0.5 * P["sigma"] ** 2) * dt + P["sigma"] * np.sqrt(dt) * z, axis=1
    )
    payoff = np.exp(-P["r"] * P["t"]) * np.maximum(np.exp(log_s.mean(axis=1)) - P["k"], 0.0)
    se = payoff.std(ddof=1) / np.sqrt(n)
    assert abs(payoff.mean() - pr.geometric_asian_call(**P, m=m)) < 4 * se


def test_asian_call_is_cheaper_than_european_and_control_variate_helps():
    rng = np.random.default_rng(4)
    plain = pr.mc_asian_call(**P, m=30, n=50_000, rng=rng, control_variate=False)
    cv = pr.mc_asian_call(**P, m=30, n=50_000, rng=rng)
    assert cv.value < pr.bs_call(**P)
    assert cv.se < 0.2 * plain.se
    assert abs(cv.value - plain.value) < 4 * plain.se


def test_pathwise_and_finite_difference_greeks_match_black_scholes():
    n = 300_000
    delta = pr.mc_delta_pathwise(**P, n=n, rng=np.random.default_rng(5))
    fd = pr.mc_delta_finite_difference(**P, n=n, rng=np.random.default_rng(6))
    vega = pr.mc_vega_pathwise(**P, n=n, rng=np.random.default_rng(7))
    assert abs(delta.value - pr.bs_delta(**P)) < 4 * delta.se
    assert abs(fd.value - pr.bs_delta(**P)) < 4 * fd.se
    assert abs(vega.value - pr.bs_vega(**P)) < 4 * vega.se
