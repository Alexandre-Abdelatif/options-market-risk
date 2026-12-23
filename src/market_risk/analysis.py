"""Tables of the report: option prices, VaR on the last date, stress scenarios and checks."""

import numpy as np
import pandas as pd

from market_risk import black_scholes as bs
from market_risk.config import MODELS, MONTE_CARLO, ModelSettings, Position
from market_risk.data import MarketData
from market_risk.monte_carlo import METHODS, monte_carlo_price
from market_risk.portfolio import option_inputs, scenario_pnl, state_at
from market_risk.var import draw_normals, risk_on_date


def without_options(positions: tuple[Position, ...]) -> tuple[Position, ...]:
    """The same portfolio with the currency balances only."""
    return tuple(position for position in positions if not position.is_option)


def pricing_table(
    market: MarketData, row: int, positions: tuple[Position, ...], settings: ModelSettings
) -> pd.DataFrame:
    """Formula against Monte Carlo for each option, in euros for the whole notional."""
    state = state_at(market, row)
    rows = []
    for position in filter(lambda p: p.is_option, positions):
        inputs = (state.spot[state.currencies.index(position.currency)],)
        inputs += option_inputs(position, state)
        size = abs(position.notional)
        exact = float(bs.price(position.kind, *inputs))
        results = {
            method: monte_carlo_price(
                position.kind, *inputs, settings.pricing_simulations, settings.seed, method
            )
            for method in METHODS
        }
        best = results["both"]
        line = {
            "Option": position.name,
            "Black-Scholes": size * exact,
            "Monte Carlo": size * best.price,
            "95% interval, low": size * best.interval[0],
            "95% interval, high": size * best.interval[1],
        }
        for method in METHODS:
            line[f"Standard error, {method}"] = size * results[method].std_error
        line["Variance divided by"] = (results["plain"].std_error / best.std_error) ** 2
        line["Implied volatility from the formula price"] = bs.implied_vol(
            position.kind, exact, *inputs[:-1]
        )
        rows.append(line)
    return pd.DataFrame(rows)


def var_table(
    market: MarketData, row: int, positions: tuple[Position, ...], settings: ModelSettings
) -> pd.DataFrame:
    """One-day VaR and ES of each model, with and without the options."""
    normals = draw_normals(settings, len(market.currencies))
    full = risk_on_date(market, row, positions, settings, normals)
    cash = risk_on_date(market, row, without_options(positions), settings, normals)
    return pd.DataFrame(
        [
            {
                "Level": level,
                "Model": model,
                "VaR (EUR)": full[model, level][0],
                "ES (EUR)": full[model, level][1],
                "VaR without options (EUR)": cash[model, level][0],
                "ES without options (EUR)": cash[model, level][1],
            }
            for level in settings.var_levels
            for model in MODELS
        ]
    )


def stress_table(
    market: MarketData,
    row: int,
    positions: tuple[Position, ...],
    settings: ModelSettings,
    n_days: int = 5,
) -> pd.DataFrame:
    """Replay every past day on the portfolio of `row` and keep the largest losses."""
    state = state_at(market, row)
    history = market.returns[1 : row + 1]
    pnl = scenario_pnl(positions, state, history)
    worst = np.argsort(pnl)[:n_days]
    table = pd.DataFrame({"Day replayed": market.dates[worst + 1]})
    for i, currency in enumerate(market.currencies):
        table[f"{currency} against EUR"] = np.exp(history[worst, i]) - 1
    table["P&L (EUR)"] = pnl[worst]
    table["P&L without options (EUR)"] = scenario_pnl(
        without_options(positions), state, history[worst]
    )
    points = 100 * settings.stress_vol_shock
    table[f"P&L with volatility +{points:g} points (EUR)"] = scenario_pnl(
        positions, state, history[worst], settings.stress_vol_shock
    )
    return table


def monte_carlo_noise(
    market: MarketData,
    row: int,
    positions: tuple[Position, ...],
    settings: ModelSettings,
    level: float,
    n_seeds: int = 20,
) -> tuple[float, float]:
    """Mean and standard deviation of the Monte Carlo VaR over several seeds."""
    values = []
    for seed in range(n_seeds):
        normals = draw_normals(settings, len(market.currencies), seed)
        figures = risk_on_date(market, row, positions, settings, normals)
        values.append(figures[MONTE_CARLO, level][0])
    return float(np.mean(values)), float(np.std(values, ddof=1))


def _greek_error(kind: str, s: float, k: float, t: float, r: float, q: float, vol: float) -> float:
    """Largest relative gap between the analytic Greeks and central finite differences."""

    def value(ds=0.0, dt=0.0, dr=0.0, dq=0.0, dvol=0.0) -> float:
        return float(bs.price(kind, s + ds, k, t + dt, r + dr, q + dq, vol + dvol))

    h, hs = 1e-5, 1e-4 * s
    numerical = {
        "delta": (value(ds=hs) - value(ds=-hs)) / (2 * hs),
        "gamma": (value(ds=hs) - 2 * value() + value(ds=-hs)) / hs**2,
        "vega": (value(dvol=h) - value(dvol=-h)) / (2 * h),
        "theta": -(value(dt=h) - value(dt=-h)) / (2 * h),
        "rho": (value(dr=h) - value(dr=-h)) / (2 * h),
        "rho_foreign": (value(dq=h) - value(dq=-h)) / (2 * h),
    }
    analytic = bs.greeks(kind, s, k, t, r, q, vol)
    return max(abs(getattr(analytic, name) / number - 1) for name, number in numerical.items())


def checks_table(
    market: MarketData, row: int, positions: tuple[Position, ...], settings: ModelSettings
) -> pd.DataFrame:
    """Compare the results with another method. Each line has an explicit tolerance."""
    state = state_at(market, row)
    rows = []

    def add(name: str, difference: float, tolerance: float) -> None:
        rows.append(
            {
                "Check": name,
                "Difference": difference,
                "Tolerance": tolerance,
                "Passed": abs(difference) <= tolerance,
            }
        )

    # Hull, Options, Futures and Other Derivatives: S=42, K=40, r=10%, vol=20%, six months
    add("Hull textbook call, 4.76", bs.price("call", 42, 40, 0.5, 0.1, 0, 0.2) - 4.76, 0.005)
    add("Hull textbook put, 0.81", bs.price("put", 42, 40, 0.5, 0.1, 0, 0.2) - 0.81, 0.005)
    for position in filter(lambda p: p.is_option, positions):
        s = state.spot[state.currencies.index(position.currency)]
        k, t, r, q, vol = option_inputs(position, state)
        gap = bs.price("call", s, k, t, r, q, vol) - bs.price("put", s, k, t, r, q, vol)
        parity = (gap - (s * np.exp(-q * t) - k * np.exp(-r * t))) / s
        add(f"{position.name}: put-call parity, relative to spot", parity, 1e-12)
        error = _greek_error(position.kind, s, k, t, r, q, vol)
        add(f"{position.name}: Greeks against finite differences, relative", error, 1e-3)
        exact = bs.price(position.kind, s, k, t, r, q, vol)
        simulated = monte_carlo_price(
            position.kind, s, k, t, r, q, vol, settings.pricing_simulations, settings.seed
        )
        add(
            f"{position.name}: Monte Carlo against formula, in standard errors",
            (simulated.price - exact) / simulated.std_error,
            3.0,
        )
        implied = bs.implied_vol(position.kind, exact, s, k, t, r, q)
        add(f"{position.name}: implied volatility round trip", implied - vol, 1e-8)
    return pd.DataFrame(rows)
