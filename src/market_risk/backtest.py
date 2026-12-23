"""Rolling backtest of the VaR and statistical tests on the exceptions."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2

from market_risk.config import MODELS, MONTE_CARLO_EWMA, ModelSettings, Position
from market_risk.data import MarketData
from market_risk.portfolio import scenario_pnl, state_at
from market_risk.var import draw_normals, risk_on_date

PNL = ("pnl", "", "")


def run_backtest(
    market: MarketData, positions: tuple[Position, ...], settings: ModelSettings
) -> pd.DataFrame:
    """Compare each VaR, computed at the close of day t, with the P&L of day t+1.

    The P&L is hypothetical: the portfolio of day t is revalued with the spots of day t+1 and
    everything else unchanged. Columns: PNL and (measure, model, level).
    """
    normals = draw_normals(settings, len(market.currencies))
    records, dates = [], []
    for row in range(settings.window, len(market.dates) - 1):
        pnl = scenario_pnl(positions, state_at(market, row), market.returns[row + 1])[0]
        record: dict[tuple, float] = {PNL: float(pnl)}
        figures = risk_on_date(market, row, positions, settings, normals)
        for (model, level), (var, es) in figures.items():
            record["var", model, level] = var
            record["es", model, level] = es
        records.append(record)
        dates.append(market.dates[row + 1])
    if not records:
        raise ValueError(f"The backtest needs more than {settings.window + 1} days of data")
    result = pd.DataFrame(records, index=pd.DatetimeIndex(dates, name="date"))
    result.columns = pd.MultiIndex.from_tuples(result.columns, names=["measure", "model", "level"])
    return result


@dataclass(frozen=True)
class LikelihoodRatioTest:
    """Statistic and p-value. A small p-value rejects the model."""

    statistic: float
    p_value: float


def kupiec_test(exceptions: np.ndarray, level: float) -> LikelihoodRatioTest:
    """Is the frequency of exceptions equal to 1 - level?"""
    exceptions = np.asarray(exceptions, dtype=bool)
    n, x = len(exceptions), int(exceptions.sum())
    if n == 0:
        raise ValueError("No observation to test")
    p, observed = 1 - level, x / n
    expected_ll = xlogy(n - x, 1 - p) + xlogy(x, p)
    observed_ll = xlogy(n - x, 1 - observed) + xlogy(x, observed)
    statistic = max(float(2 * (observed_ll - expected_ll)), 0.0)
    return LikelihoodRatioTest(statistic, float(chi2.sf(statistic, 1)))


def independence_test(exceptions: np.ndarray) -> LikelihoodRatioTest:
    """Christoffersen: is an exception as likely after an exception as after a normal day?"""
    hits = np.asarray(exceptions, dtype=bool)
    if len(hits) < 2:
        raise ValueError("At least two observations are needed")
    before, after = hits[:-1], hits[1:]
    n00, n01 = int((~before & ~after).sum()), int((~before & after).sum())
    n10, n11 = int((before & ~after).sum()), int((before & after).sum())
    p01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    p = (n01 + n11) / (len(hits) - 1)
    independent = xlogy(n00 + n10, 1 - p) + xlogy(n01 + n11, p)
    dependent = xlogy(n00, 1 - p01) + xlogy(n01, p01) + xlogy(n10, 1 - p11) + xlogy(n11, p11)
    statistic = max(float(2 * (dependent - independent)), 0.0)
    return LikelihoodRatioTest(statistic, float(chi2.sf(statistic, 1)))


def conditional_coverage_test(exceptions: np.ndarray, level: float) -> LikelihoodRatioTest:
    """Christoffersen: right frequency and independence together (two degrees of freedom)."""
    statistic = kupiec_test(exceptions, level).statistic + independence_test(exceptions).statistic
    return LikelihoodRatioTest(statistic, float(chi2.sf(statistic, 2)))


def exceptions_of(backtest: pd.DataFrame, model: str, level: float) -> pd.Series:
    """True on the days when the loss is larger than the VaR."""
    return -backtest[PNL] > backtest["var", model, level]


def summarise(backtest: pd.DataFrame, settings: ModelSettings) -> pd.DataFrame:
    """One line per level and model with the exceptions and the tests."""
    pnl = backtest[PNL]
    rows = []
    for level in settings.var_levels:
        for model in MODELS:
            hits = exceptions_of(backtest, model, level)
            tests = {
                "Kupiec p-value": kupiec_test(hits, level).p_value,
                "Independence p-value": independence_test(hits).p_value,
                "Conditional coverage p-value": conditional_coverage_test(hits, level).p_value,
            }
            es = backtest["es", model, level]
            rows.append(
                {
                    "Level": level,
                    "Model": model,
                    "Days": len(hits),
                    "Expected exceptions": round((1 - level) * len(hits), 1),
                    "Exceptions": int(hits.sum()),
                    "Exception rate": float(hits.mean()),
                    **tests,
                    "Passes all tests": min(tests.values()) > settings.test_significance,
                    "Average VaR (EUR)": backtest["var", model, level].mean(),
                    "Loss / ES on exception days": -pnl[hits].sum() / es[hits].sum()
                    if hits.any()
                    else np.nan,
                    "Most exceptions in one year": int(hits.groupby(hits.index.year).sum().max()),
                    "Exceptions, last 250 days": int(hits.tail(250).sum()),
                }
            )
    return pd.DataFrame(rows)


def periods(backtest: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The whole backtest and its two halves, named by their first and last month."""
    half = len(backtest) // 2
    parts = (backtest, backtest.iloc[:half], backtest.iloc[half:])
    return {f"{part.index[0]:%Y-%m} to {part.index[-1]:%Y-%m}": part for part in parts}


def period_table(backtest: pd.DataFrame, settings: ModelSettings) -> pd.DataFrame:
    """The same summary on the whole backtest and on each half."""
    tables = []
    for name, part in periods(backtest).items():
        table = summarise(part, settings)
        table.insert(0, "Period", name)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def alert_table(backtest: pd.DataFrame, limit_model: str, level: float) -> pd.DataFrame:
    """Does the limit fail more often when the EWMA VaR is above it?

    Both figures are known the day before the loss, so the alert can be used in practice.
    """
    rows = []
    for name, part in periods(backtest).items():
        alert = part["var", MONTE_CARLO_EWMA, level] > part["var", limit_model, level]
        hits = exceptions_of(part, limit_model, level)
        for active in (True, False):
            days = alert == active
            rows.append(
                {
                    "Period": name,
                    "EWMA VaR above the limit": bool(active),
                    "Days": int(days.sum()),
                    "Share of days": float(days.mean()),
                    "Exceptions of the limit": int(hits[days].sum()),
                    "Exception rate": float(hits[days].mean()) if days.any() else np.nan,
                }
            )
    return pd.DataFrame(rows)
