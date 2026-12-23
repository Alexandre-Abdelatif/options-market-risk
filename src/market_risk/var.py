"""One-day Value at Risk and Expected Shortfall, reported as positive losses in euros."""

import numpy as np
from scipy.stats import norm

from market_risk.config import (
    HISTORICAL,
    MONTE_CARLO,
    MONTE_CARLO_EWMA,
    PARAMETRIC,
    ModelSettings,
    Position,
)
from market_risk.data import MarketData
from market_risk.portfolio import delta_exposure, scenario_pnl, state_at

RiskFigures = dict[tuple[str, float], tuple[float, float]]  # (model, level) -> (VaR, ES)


def empirical_var_es(pnl: np.ndarray, level: float) -> tuple[float, float]:
    """VaR = loss quantile of the scenarios, ES = mean of the losses at or beyond the VaR."""
    quantile = np.quantile(pnl, 1 - level)
    return float(-quantile), float(-pnl[pnl <= quantile].mean())


def normal_var_es(std: float, level: float) -> tuple[float, float]:
    """VaR and ES of a normal P&L with zero mean."""
    z = norm.ppf(level)
    return float(z * std), float(norm.pdf(z) / (1 - level) * std)


def covariance(returns: np.ndarray, decay: float | None = None) -> np.ndarray:
    """Zero-mean covariance of daily returns. With a decay, recent days weigh more (EWMA)."""
    n = len(returns)
    weights = np.ones(n) if decay is None else decay ** np.arange(n - 1, -1, -1)
    weights = weights / weights.sum()
    return (returns * weights[:, None]).T @ returns


def draw_normals(settings: ModelSettings, n_currencies: int, seed: int | None = None) -> np.ndarray:
    """Antithetic standard normal draws. The same draws are reused on every date."""
    rng = np.random.default_rng(settings.seed if seed is None else seed)
    half = rng.standard_normal((settings.simulations // 2, n_currencies))
    return np.vstack([half, -half])


def risk_on_date(
    market: MarketData,
    row: int,
    positions: tuple[Position, ...],
    settings: ModelSettings,
    normals: np.ndarray,
) -> RiskFigures:
    """VaR and ES for the day after `row`, using returns up to and including `row`."""
    if row < settings.window:
        raise ValueError(f"Row {row} has less than {settings.window} past returns")
    state = state_at(market, row)
    past = market.returns[row - settings.window + 1 : row + 1]
    cov = covariance(past)
    cov_ewma = covariance(past, settings.ewma_lambda)
    scenarios = {
        HISTORICAL: past,
        MONTE_CARLO: normals @ np.linalg.cholesky(cov).T,
        MONTE_CARLO_EWMA: normals @ np.linalg.cholesky(cov_ewma).T,
    }
    figures: RiskFigures = {}
    for model, returns in scenarios.items():
        pnl = scenario_pnl(positions, state, returns)
        for level in settings.var_levels:
            figures[model, level] = empirical_var_es(pnl, level)
    exposure = delta_exposure(positions, state)
    std = float(np.sqrt(exposure @ cov @ exposure))
    for level in settings.var_levels:
        figures[PARAMETRIC, level] = normal_var_es(std, level)
    return figures
