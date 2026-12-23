"""Synthetic market used by the tests: no download, no committed data."""

import numpy as np
import pandas as pd
import pytest

from market_risk.config import ModelSettings, Position
from market_risk.data import MarketData, build_market

CURRENCIES = ("USD", "GBP")


@pytest.fixture
def table() -> pd.DataFrame:
    """300 business days of simulated quotes and constant policy rates."""
    rng = np.random.default_rng(1)
    returns = rng.multivariate_normal(
        [0, 0], [[0.006**2, 0.5 * 0.006 * 0.005], [0.5 * 0.006 * 0.005, 0.005**2]], size=300
    )
    dates = pd.bdate_range("2020-01-01", periods=300, name="date")
    quotes = np.array([1.1, 0.85]) * np.exp(returns.cumsum(axis=0))
    table = pd.DataFrame(quotes, index=dates, columns=["fx_USD", "fx_GBP"])
    return table.assign(rate_EUR=2.0, rate_USD=4.0, rate_GBP=3.0)


@pytest.fixture
def settings() -> ModelSettings:
    return ModelSettings(
        window=100,
        option_vol_window=40,
        trading_days=252,
        ewma_lambda=0.94,
        simulations=2000,
        pricing_simulations=20_000,
        seed=1,
        var_levels=(0.975, 0.99),
        test_significance=0.05,
        stress_vol_shock=0.05,
    )


@pytest.fixture
def market(table: pd.DataFrame, settings: ModelSettings) -> MarketData:
    return build_market(table, CURRENCIES, settings.option_vol_window, settings.trading_days)


@pytest.fixture
def positions() -> tuple[Position, ...]:
    return (
        Position("USD cash", "spot", "USD", 1000),
        Position("GBP loan", "spot", "GBP", -400),
        Position("USD put", "put", "USD", 1000, moneyness=0.98, maturity=0.25),
        Position("GBP call", "call", "GBP", -400, moneyness=1.02, maturity=0.5),
    )
