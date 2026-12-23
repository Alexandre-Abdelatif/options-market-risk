"""Option formulas against published values, identities, QuantLib and simulation."""

from dataclasses import asdict

import numpy as np
import pytest
import QuantLib as ql

from market_risk import black_scholes as bs
from market_risk.monte_carlo import monte_carlo_price

# kind, spot, strike, maturity, domestic rate, foreign rate, volatility
CASES = [
    ("call", 1.10, 1.05, 0.25, 0.02, 0.045, 0.08),
    ("put", 1.10, 1.05, 0.25, 0.02, 0.045, 0.08),
    ("call", 0.0058, 0.0062, 1.0, 0.025, -0.001, 0.12),
    ("put", 0.0058, 0.0062, 1.0, 0.025, -0.001, 0.12),
    ("put", 100.0, 140.0, 0.1, 0.0, 0.0, 0.35),
]


def test_hull_textbook_values():
    assert bs.price("call", 42, 40, 0.5, 0.1, 0, 0.2) == pytest.approx(4.76, abs=0.005)
    assert bs.price("put", 42, 40, 0.5, 0.1, 0, 0.2) == pytest.approx(0.81, abs=0.005)


@pytest.mark.parametrize("case", CASES)
def test_put_call_parity(case):
    _, s, k, t, r, q, vol = case
    gap = bs.price("call", s, k, t, r, q, vol) - bs.price("put", s, k, t, r, q, vol)
    assert gap == pytest.approx(s * np.exp(-q * t) - k * np.exp(-r * t), abs=1e-12 * s)


@pytest.mark.parametrize("case", CASES)
def test_price_and_greeks_match_quantlib(case):
    kind, s, k, t, r, q, vol = case
    payoff = ql.PlainVanillaPayoff(ql.Option.Call if kind == "call" else ql.Option.Put, k)
    forward = s * np.exp((r - q) * t)
    other = ql.BlackCalculator(payoff, forward, vol * np.sqrt(t), np.exp(-r * t))
    assert bs.price(*case) == pytest.approx(other.value(), rel=1e-10)
    expected = {
        "delta": other.delta(s),
        "gamma": other.gamma(s),
        "vega": other.vega(t),
        "theta": other.theta(s, t),
        "rho": other.rho(t),
        "rho_foreign": other.dividendRho(t),
    }
    assert asdict(bs.greeks(*case)) == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("case", CASES)
def test_implied_vol_gives_back_the_volatility(case):
    kind, *inputs, vol = case
    assert bs.implied_vol(kind, bs.price(*case), *inputs) == pytest.approx(vol, abs=1e-6)


@pytest.mark.parametrize("target", [0.0, 0.04, 1.2])
def test_implied_vol_refuses_a_price_with_arbitrage(target):
    # the call is worth at least 1.10 - 1.05 = 0.05 and at most the spot, 1.10
    with pytest.raises(ValueError, match="no-arbitrage"):
        bs.implied_vol("call", target, 1.10, 1.05, 0.25, 0.0, 0.0)


@pytest.mark.parametrize(
    "inputs",
    [(0, 1, 1, 0, 0, 0.1), (1, -1, 1, 0, 0, 0.1), (1, 1, 0, 0, 0, 0.1), (1, 1, 1, 0, 0, 0)],
)
def test_invalid_inputs_are_refused(inputs):
    with pytest.raises(ValueError, match="must be positive"):
        bs.price("call", *inputs)
    with pytest.raises(ValueError, match="kind"):
        bs.price("forward", 1, 1, 1, 0, 0, 0.1)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("method", ["plain", "antithetic", "control", "both"])
def test_monte_carlo_agrees_with_the_formula(case, method):
    result = monte_carlo_price(*case, n=50_000, seed=3, method=method)
    assert abs(result.price - bs.price(*case)) < 4 * result.std_error


def test_interval_covers_the_true_price_about_95_times_out_of_100():
    case = CASES[0]
    exact = bs.price(*case)
    intervals = [monte_carlo_price(*case, n=2000, seed=seed).interval for seed in range(400)]
    coverage = np.mean([low < exact < high for low, high in intervals])
    assert 0.92 < coverage < 0.98


def test_variance_reduction_lowers_the_standard_error():
    errors = {
        method: monte_carlo_price(*CASES[0], n=20_000, seed=3, method=method).std_error
        for method in ("plain", "antithetic", "control", "both")
    }
    assert errors["both"] < min(errors["antithetic"], errors["control"])
    assert max(errors["antithetic"], errors["control"]) < errors["plain"]
