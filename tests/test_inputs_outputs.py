"""Configuration, data checks and a complete run on synthetic data."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from market_risk.__main__ import run
from market_risk.config import load_config
from market_risk.data import check_market_table, load_market_table
from market_risk.download import build_table

CONFIG = Path(__file__).parents[1] / "config.toml"


def test_a_past_date_never_receives_a_later_policy_rate():
    dates = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    ecb = pd.DataFrame({"TIME_PERIOD": dates, "CURRENCY": "USD", "OBS_VALUE": [1.1, np.nan, 1.2]})
    bis_dates = pd.to_datetime(["2020-01-01", "2020-01-05", "2020-01-07"])
    bis = pd.concat(
        pd.DataFrame({"TIME_PERIOD": bis_dates, "REF_AREA": area, "OBS_VALUE": [1.0, 2.0, 3.0]})
        for area in ("XM", "US")
    )
    table = build_table(ecb, bis, ("USD",))
    assert table["fx_USD"].tolist() == [1.1, 1.2]  # the holiday without value is dropped
    assert table["rate_USD"].tolist() == [1.0, 2.0]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: t.drop(columns="rate_USD"), "Missing columns"),
        (lambda t: t.replace(t["fx_USD"].iloc[5], np.nan), "Missing value"),
        (lambda t: t.iloc[::-1], "increasing order"),
        (lambda t: t.drop(t.index[50:70]), "Gap of"),
        (lambda t: t.assign(fx_USD=-t["fx_USD"]), "must be positive"),
        (lambda t: t.assign(fx_USD=t["fx_USD"].where(t.index != t.index[9], 9)), "Daily move"),
    ],
)
def test_bad_data_is_refused(table, change, message):
    check_market_table(table, ("USD", "GBP"))
    with pytest.raises(ValueError, match=message):
        check_market_table(change(table), ("USD", "GBP"))


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('kind = "put"', 'kind = "future"', "kind must be"),
        ("maturity = 0.25", "maturity = 0", "positive maturity"),
        ('currency = "CHF"', 'currency = "SEK"', "No market data"),
        ("ewma_lambda = 0.94", "ewma_lambda = 1.2", "ewma_lambda"),
        ('model = "Historical"', 'model = "Magic"', "limit model"),
    ],
)
def test_bad_configuration_is_refused(tmp_path, old, new, message):
    text = CONFIG.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "config.toml"
    path.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_missing_files_give_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Configuration file"):
        load_config(tmp_path / "absent.toml")
    with pytest.raises(FileNotFoundError, match=r"market_risk\.download"):
        load_market_table(tmp_path / "absent.csv")


def test_complete_run_writes_a_readable_workbook(tmp_path, table):
    """The whole program on 300 synthetic days, with a short window."""
    text = CONFIG.read_text(encoding="utf-8")
    for name, value in {
        "window": "100",
        "option_vol_window": "40",
        "simulations": "500",
        "pricing_simulations": "20_000",
        "windows": "[80]",
    }.items():
        text = re.sub(rf"^{name} = \S+( \d+\])?", f"{name} = {value}", text, flags=re.MULTILINE)
    (tmp_path / "config.toml").write_text(text, encoding="utf-8")
    (tmp_path / "data").mkdir()
    table = table.assign(
        fx_JPY=table["fx_USD"] * 110 * table["fx_GBP"],
        fx_CHF=table["fx_GBP"] ** 0.5,
        rate_JPY=0.0,
        rate_CHF=0.0,
    )
    # small independent noise, so that the four currencies are not linked by a formula
    noise = np.random.default_rng(5).normal(1, 0.003, size=(len(table), 2))
    table[["fx_JPY", "fx_CHF"]] *= noise
    table.to_csv(tmp_path / "data" / "market_data.csv")

    config = load_config(tmp_path / "config.toml")
    assert (config.model.window, config.sensitivity_windows) == (100, (80,))
    run(config)

    book = load_workbook(tmp_path / "output" / "market_risk_report.xlsx")
    assert {"Summary", "Positions", "VaR", "Backtest", "Exceptions", "Checks"} <= set(
        book.sheetnames
    )
    positions = book["Positions"]
    values = [positions.cell(row, 9).value for row in range(5, 13)]
    assert values[-1] == pytest.approx(sum(values[:-1]))  # total line
    assert book["Scenarios"].max_row == 4 + 100
    texts = [c.value for sheet in book for row in sheet for c in row if isinstance(c.value, str)]
    assert not [text for text in texts if text.startswith("#") or text == "nan"]
    assert (tmp_path / "output" / "backtest.png").stat().st_size > 10_000
