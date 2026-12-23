"""Value and Greeks of the portfolio on one date."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from market_risk import black_scholes as bs
from market_risk.config import Position
from market_risk.data import MarketData


@dataclass(frozen=True)
class MarketState:
    """What is known on one date, one value per currency."""

    currencies: tuple[str, ...]
    spot: np.ndarray
    vol: np.ndarray
    foreign_rate: np.ndarray
    domestic_rate: float


def state_at(market: MarketData, row: int) -> MarketState:
    """Market state of one row of the data."""
    if np.isnan(market.vol[row]).any():
        raise ValueError(f"Not enough history for the volatility on {market.dates[row].date()}")
    return MarketState(
        market.currencies,
        market.spot[row],
        market.vol[row],
        market.foreign_rate[row],
        float(market.domestic_rate[row]),
    )


def option_inputs(position: Position, state: MarketState) -> tuple[float, ...]:
    """Strike, maturity, domestic rate, foreign rate and volatility of an option."""
    i = state.currencies.index(position.currency)
    strike = position.moneyness * state.spot[i]
    return strike, position.maturity, state.domestic_rate, state.foreign_rate[i], state.vol[i]


def position_values(
    positions: tuple[Position, ...],
    state: MarketState,
    spots: np.ndarray,
    vol_shock: float = 0.0,
) -> np.ndarray:
    """Euro value of each position (columns) for each scenario of spots (rows).

    Strikes, maturities and rates stay those of the state. Options are fully repriced.
    """
    spots = np.atleast_2d(spots)
    values = np.empty((len(spots), len(positions)))
    for j, position in enumerate(positions):
        s = spots[:, state.currencies.index(position.currency)]
        if position.is_option:
            k, t, r, q, vol = option_inputs(position, state)
            s = bs.price(position.kind, s, k, t, r, q, vol + vol_shock)
        values[:, j] = position.notional * s
    return values


def scenario_pnl(
    positions: tuple[Position, ...],
    state: MarketState,
    log_returns: np.ndarray,
    vol_shock: float = 0.0,
) -> np.ndarray:
    """Portfolio profit or loss in euros for each scenario of log returns."""
    base = position_values(positions, state, state.spot).sum()
    shocked = state.spot * np.exp(np.atleast_2d(log_returns))
    return position_values(positions, state, shocked, vol_shock).sum(axis=1) - base


def delta_exposure(positions: tuple[Position, ...], state: MarketState) -> np.ndarray:
    """Delta times spot per currency: the euro amount held in each currency, to first order."""
    exposure = np.zeros(len(state.currencies))
    for position in positions:
        i = state.currencies.index(position.currency)
        delta = 1.0
        if position.is_option:
            delta = bs.greeks(position.kind, state.spot[i], *option_inputs(position, state)).delta
        exposure[i] += position.notional * delta * state.spot[i]
    return exposure


def position_table(positions: tuple[Position, ...], state: MarketState) -> pd.DataFrame:
    """Description, value and Greeks of each position, in euros."""
    values = position_values(positions, state, state.spot)[0]
    rows = []
    for position, value in zip(positions, values, strict=True):
        i = state.currencies.index(position.currency)
        s, n = state.spot[i], position.notional
        row = {
            "Position": position.name,
            "Type": position.kind,
            "Currency": position.currency,
            "Notional (foreign currency)": n,
            "Spot (EUR)": s,
            "Strike (EUR)": None,
            "Maturity (years)": None,
            "Volatility": None,
            "Value (EUR)": value,
            "Delta: spot +1%": 0.01 * value,
            "Gamma: change of delta for spot +1%": 0.0,
            "Vega: volatility +1 point": 0.0,
            "Theta: one calendar day": 0.0,
            "Rho: EUR rate +1 point": 0.0,
        }
        if position.is_option:
            k, t, r, q, vol = option_inputs(position, state)
            unit = bs.greeks(position.kind, s, k, t, r, q, vol)
            row |= {
                "Strike (EUR)": k,
                "Maturity (years)": t,
                "Volatility": vol,
                "Delta: spot +1%": n * unit.delta * s * 0.01,
                "Gamma: change of delta for spot +1%": n * unit.gamma * (0.01 * s) ** 2,
                "Vega: volatility +1 point": n * unit.vega * 0.01,
                "Theta: one calendar day": n * unit.theta / 365,
                "Rho: EUR rate +1 point": n * unit.rho * 0.01,
            }
        rows.append(row)
    return pd.DataFrame(rows)
