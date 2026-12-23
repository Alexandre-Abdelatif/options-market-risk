"""Market data: loading, checks, returns and volatilities known on each date."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MAX_GAP_DAYS = 10
MAX_DAILY_MOVE = 0.25


def check_market_table(table: pd.DataFrame, currencies: tuple[str, ...]) -> None:
    """Stop with a clear message if the data cannot be used."""
    expected = [f"fx_{c}" for c in currencies] + [f"rate_{c}" for c in ("EUR", *currencies)]
    missing = [column for column in expected if column not in table.columns]
    if missing:
        raise ValueError(f"Missing columns in the market data: {', '.join(missing)}")
    if table[expected].isna().any().any():
        bad = table.index[table[expected].isna().any(axis=1)][0]
        raise ValueError(f"Missing value in the market data on {bad.date()}")
    if not table.index.is_monotonic_increasing or table.index.has_duplicates:
        raise ValueError("Dates must be unique and in increasing order")
    gaps = table.index.to_series().diff().dt.days
    if gaps.max() > MAX_GAP_DAYS:
        raise ValueError(f"Gap of {gaps.max():.0f} days in the data before {gaps.idxmax().date()}")
    fx = table[[f"fx_{c}" for c in currencies]]
    if (fx <= 0).any().any():
        raise ValueError("Exchange rates must be positive")
    moves = np.log(fx).diff().abs()
    if moves.max().max() > MAX_DAILY_MOVE:
        raise ValueError(f"Daily move above {MAX_DAILY_MOVE:.0%} in {moves.max().idxmax()}")


@dataclass(frozen=True)
class MarketData:
    """Arrays with one row per date. Row t only uses data published up to date t."""

    dates: pd.DatetimeIndex
    currencies: tuple[str, ...]
    spot: np.ndarray  # euros per unit of foreign currency
    returns: np.ndarray  # daily log returns, row 0 is NaN
    vol: np.ndarray  # annual volatility over the trailing window
    foreign_rate: np.ndarray
    domestic_rate: np.ndarray


def load_market_table(path: Path) -> pd.DataFrame:
    """Read the CSV file written by the download script."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m market_risk.download")
    return pd.read_csv(path, index_col="date", parse_dates=["date"])


def build_market(
    table: pd.DataFrame, currencies: tuple[str, ...], vol_window: int, trading_days: int
) -> MarketData:
    """Convert published quotes into euro prices, returns and trailing volatilities."""
    check_market_table(table, currencies)
    # The ECB publishes foreign currency per euro. The option formulas need the euro price
    # of one unit of foreign currency.
    spot = 1.0 / table[[f"fx_{c}" for c in currencies]]
    returns = np.log(spot).diff()
    vol = returns.rolling(vol_window).std() * np.sqrt(trading_days)
    return MarketData(
        dates=pd.DatetimeIndex(table.index),
        currencies=currencies,
        spot=spot.to_numpy(),
        returns=returns.to_numpy(),
        vol=vol.to_numpy(),
        foreign_rate=table[[f"rate_{c}" for c in currencies]].to_numpy() / 100,
        domestic_rate=table["rate_EUR"].to_numpy() / 100,
    )
