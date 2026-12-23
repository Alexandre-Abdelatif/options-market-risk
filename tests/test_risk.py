"""VaR, Expected Shortfall and backtest."""

from dataclasses import replace

import numpy as np
import pytest

from market_risk.analysis import checks_table, stress_table, without_options
from market_risk.backtest import (
    PNL,
    alert_table,
    conditional_coverage_test,
    exceptions_of,
    independence_test,
    kupiec_test,
    run_backtest,
    summarise,
)
from market_risk.config import MODELS, MONTE_CARLO, PARAMETRIC
from market_risk.data import build_market
from market_risk.portfolio import delta_exposure, position_table, scenario_pnl, state_at
from market_risk.var import covariance, draw_normals, empirical_var_es, normal_var_es, risk_on_date


def test_normal_var_and_es_known_values():
    var, es = normal_var_es(1.0, 0.99)
    assert var == pytest.approx(2.3263, abs=1e-4)
    assert es == pytest.approx(2.6652, abs=1e-4)


def test_empirical_var_and_es_by_hand():
    pnl = np.arange(-50.0, 51.0)  # 101 values, the 5% quantile is exactly -45
    var, es = empirical_var_es(pnl, 0.95)
    assert var == pytest.approx(45)
    assert es == pytest.approx(np.mean([50, 49, 48, 47, 46, 45]))


def test_ewma_covariance_matches_the_recursion():
    returns = np.random.default_rng(0).normal(size=(400, 2))
    recursive = np.zeros((2, 2))
    for row in returns:
        recursive = 0.94 * recursive + 0.06 * np.outer(row, row)
    np.testing.assert_allclose(covariance(returns, 0.94), recursive, rtol=1e-8)


def test_monte_carlo_equals_parametric_without_options(market, positions, settings):
    many = replace(settings, simulations=200_000)
    normals = draw_normals(many, 2)
    figures = risk_on_date(market, 200, without_options(positions), many, normals)
    for level in settings.var_levels:
        assert figures[MONTE_CARLO, level] == pytest.approx(figures[PARAMETRIC, level], rel=0.03)


def test_delta_exposure_matches_a_small_revaluation(market, positions):
    state = state_at(market, 200)
    bump = 1e-6
    numerical = scenario_pnl(positions, state, bump * np.eye(2)) / bump
    np.testing.assert_allclose(delta_exposure(positions, state), numerical, rtol=1e-3)


def test_option_gains_and_losses_are_not_linear(market, positions):
    long_put = (positions[2],)
    state = state_at(market, 200)
    crash, rally = scenario_pnl(long_put, state, np.array([[-0.1, 0], [0.1, 0]]))
    premium = position_table(long_put, state)["Value (EUR)"].iloc[0]
    assert crash > -rally  # long gamma: gains more than it loses
    assert -rally <= premium  # the buyer cannot lose more than the premium


def test_var_ignores_the_future(table, market, positions, settings):
    row = 200
    changed = table.copy()
    changed.iloc[row + 1 :, :2] *= 1.1
    changed.iloc[row + 1 :, 2:] += 1.0
    other = build_market(changed, market.currencies, settings.option_vol_window, 252)
    normals = draw_normals(settings, 2)
    before = risk_on_date(market, row, positions, settings, normals)
    after = risk_on_date(other, row, positions, settings, normals)
    assert before == after


def test_backtest_compares_the_var_with_the_next_day(market, positions, settings):
    result = run_backtest(market, positions, settings)
    assert len(result) == len(market.dates) - 1 - settings.window
    row = 150
    day = market.dates[row + 1]
    figures = risk_on_date(market, row, positions, settings, draw_normals(settings, 2))
    expected = scenario_pnl(positions, state_at(market, row), market.returns[row + 1])[0]
    assert result.loc[day, PNL] == pytest.approx(expected)
    for (model, level), (var, es) in figures.items():
        assert result.loc[day, ("var", model, level)] == pytest.approx(var)
        assert 0 < var < es
    alert = alert_table(result, MODELS[0], 0.99)
    whole, halves = alert.iloc[:2], alert.iloc[2:]
    assert whole["Days"].sum() == halves["Days"].sum() == len(result)
    assert whole["Exceptions of the limit"].sum() == exceptions_of(result, MODELS[0], 0.99).sum()
    summary = summarise(result, settings)
    assert len(summary) == len(MODELS) * len(settings.var_levels)
    assert summary["Exceptions"].iloc[0] == exceptions_of(result, MODELS[0], 0.975).sum()


def hits(n: int, x: int) -> np.ndarray:
    return np.arange(n) < x


@pytest.mark.parametrize(
    ("level", "n", "lowest", "highest"),
    # Non-rejection regions at 5% published by Kupiec (1995)
    [(0.99, 1000, 5, 16), (0.975, 1000, 16, 35), (0.95, 1000, 38, 64), (0.99, 510, 2, 10)],
)
def test_kupiec_published_regions(level, n, lowest, highest):
    accepted = [x for x in range(n // 5) if kupiec_test(hits(n, x), level).p_value > 0.05]
    assert (accepted[0], accepted[-1]) == (lowest, highest)


def test_kupiec_without_exception_is_finite():
    # -2 ln(0.99^250) = 5.02
    assert kupiec_test(hits(250, 0), 0.99).statistic == pytest.approx(5.025, abs=0.001)


def test_independence_by_hand():
    # transitions of 0 0 1 1 0 0 1 0: n00=2, n01=2, n10=2, n11=1
    result = independence_test(np.array([0, 0, 1, 1, 0, 0, 1, 0]))
    free = 4 * np.log(1 / 2) + 2 * np.log(2 / 3) + np.log(1 / 3)
    common = 4 * np.log(4 / 7) + 3 * np.log(3 / 7)
    assert result.statistic == pytest.approx(2 * (free - common))


def test_grouped_exceptions_are_rejected_but_spread_ones_are_not():
    grouped, spread = np.zeros(1000), np.zeros(1000)
    grouped[500:510] = 1
    spread[50::100] = 1
    assert kupiec_test(grouped, 0.99).p_value == pytest.approx(1)
    assert independence_test(grouped).p_value < 0.001
    assert conditional_coverage_test(grouped, 0.99).p_value < 0.001
    assert conditional_coverage_test(spread, 0.99).p_value > 0.5


def test_checks_pass_and_stress_finds_the_worst_day(market, positions, settings):
    last = len(market.dates) - 1
    checks = checks_table(market, last, positions, settings)
    assert checks["Passed"].all(), checks[~checks["Passed"]]
    pnl = scenario_pnl(positions, state_at(market, last), market.returns[1:])
    stress = stress_table(market, last, positions, settings)
    assert stress["P&L (EUR)"].iloc[0] == pytest.approx(pnl.min())
    assert stress["Day replayed"].iloc[0] == market.dates[pnl.argmin() + 1]
