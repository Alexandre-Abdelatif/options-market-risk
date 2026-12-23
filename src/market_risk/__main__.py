"""Reproduce every result: python -m market_risk"""

import argparse
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from market_risk.analysis import (
    checks_table,
    monte_carlo_noise,
    pricing_table,
    stress_table,
    var_table,
)
from market_risk.backtest import alert_table, period_table, run_backtest, summarise
from market_risk.charts import backtest_chart, exceptions_chart
from market_risk.config import Config, load_config
from market_risk.data import MarketData, build_market, load_market_table
from market_risk.portfolio import position_table, scenario_pnl, state_at
from market_risk.report import write_report

LOGGER = logging.getLogger("market_risk")


def sensitivity_table(market: MarketData, config: Config, main: pd.DataFrame) -> pd.DataFrame:
    """Backtest with other estimation windows, compared on the same days."""
    runs = {config.model.window: main}
    for window in config.sensitivity_windows:
        LOGGER.info("Backtest with a window of %d days", window)
        settings = replace(config.model, window=window)
        runs[window] = run_backtest(market, config.positions, settings)
    first_day = max(run.index[0] for run in runs.values())
    tables = []
    for window, run in sorted(runs.items()):
        table = summarise(run.loc[first_day:], config.model)
        table.insert(0, "Window (days)", window)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def run(config: Config) -> None:
    """Price, measure, backtest, check and write the outputs."""
    settings, positions = config.model, config.positions
    market = build_market(
        load_market_table(config.data_file),
        config.currencies,
        settings.option_vol_window,
        settings.trading_days,
    )
    last = len(market.dates) - 1
    state = state_at(market, last)
    LOGGER.info("%d days of data, valuation date %s", last + 1, market.dates[last].date())

    table = position_table(positions, state)
    pricing = pricing_table(market, last, positions, settings)
    var = var_table(market, last, positions, settings)
    stress = stress_table(market, last, positions, settings)
    checks = checks_table(market, last, positions, settings)
    noise_mean, noise_std = monte_carlo_noise(market, last, positions, settings, config.limit_level)
    LOGGER.info("Backtest with a window of %d days", settings.window)
    backtest = run_backtest(market, positions, settings)
    backtest_summary = summarise(backtest, settings)
    alert = alert_table(backtest, config.limit_model, config.limit_level)
    sensitivity = sensitivity_table(market, config, backtest)
    past = slice(last - settings.window + 1, last + 1)
    scenarios = pd.DataFrame(
        {
            "Date": market.dates[past],
            "P&L (EUR)": scenario_pnl(positions, state, market.returns[past]),
        }
    )

    limit = var[(var["Model"] == config.limit_model) & (var["Level"] == config.limit_level)].iloc[0]
    tested = backtest_summary[
        (backtest_summary["Model"] == config.limit_model)
        & (backtest_summary["Level"] == config.limit_level)
    ].iloc[0]
    summary = [
        ("Valuation date", market.dates[last].date(), "yyyy-mm-dd"),
        ("Portfolio value (EUR)", float(table["Value (EUR)"].sum()), "#,##0"),
        ("Model used for the limit", f"{config.limit_model}, {config.limit_level:.0%}", "@"),
        ("One-day VaR (EUR)", limit["VaR (EUR)"], "#,##0"),
        ("One-day Expected Shortfall (EUR)", limit["ES (EUR)"], "#,##0"),
        ("Worst past day replayed today (EUR)", stress["P&L (EUR)"].iloc[0], "#,##0"),
        ("Backtest period", f"{backtest.index[0].date()} to {backtest.index[-1].date()}", "@"),
        (
            "Backtest exceptions",
            f"{tested['Exceptions']} for {tested['Expected exceptions']} expected",
            "@",
        ),
        (
            "Monte Carlo VaR over 20 seeds (EUR)",
            f"mean {noise_mean:,.0f}, standard deviation {noise_std:,.0f}",
            "@",
        ),
        (
            "Sources",
            "ECB euro foreign exchange reference rates (inverted to EUR per unit of currency) "
            "and BIS central bank policy rates.",
            "@",
        ),
    ]
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    write_report(
        output / "market_risk_report.xlsx",
        summary=summary,
        positions=table,
        pricing=pricing,
        var=var,
        stress=stress,
        backtest=backtest,
        backtest_summary=backtest_summary,
        by_period=period_table(backtest, settings),
        alert=alert,
        sensitivity=sensitivity,
        checks=checks,
        scenarios=scenarios,
        limit_model=config.limit_model,
        limit_level=config.limit_level,
    )
    backtest_chart(backtest, config.limit_level, output / "backtest.png")
    exceptions_chart(backtest, config.limit_level, output / "exceptions_per_year.png")

    for label, value, _ in summary:
        print(f"{label}: {value:,.0f}" if isinstance(value, float) else f"{label}: {value}")
    columns = [
        "Level",
        "Model",
        "Expected exceptions",
        "Exceptions",
        "Conditional coverage p-value",
    ]
    print(f"\n{var.round(3).to_string(index=False)}")
    print(f"\n{backtest_summary[[*columns, 'Passes all tests']].round(4).to_string(index=False)}")
    print(f"\n{alert.round(4).to_string(index=False)}")
    if not np.all(checks["Passed"]):
        failed = ", ".join(checks.loc[~checks["Passed"], "Check"])
        raise RuntimeError(f"The outputs were written but these checks failed: {failed}")
    LOGGER.info("Report and charts written to %s", output)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Market risk of a small currency portfolio")
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(load_config(parser.parse_args().config))


if __name__ == "__main__":
    main()
