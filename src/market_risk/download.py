"""Download the market data from the ECB and the BIS: python -m market_risk.download

Sources (no API key, reuse allowed with attribution):
- ECB euro foreign exchange reference rates, data set EXR
- BIS central bank policy rates, data set WS_CBPOL
"""

import io
import logging
from pathlib import Path

import pandas as pd
import requests

from market_risk.config import load_config
from market_risk.data import check_market_table

LOGGER = logging.getLogger(__name__)
ECB_URL = "https://data-api.ecb.europa.eu/service/data/EXR/D.{currencies}.EUR.SP00.A"
BIS_URL = "https://stats.bis.org/api/v1/data/WS_CBPOL/D.{areas}/all"
TIMEOUT_SECONDS = 300  # the ECB service can take a few minutes for the full history
AREAS = {"EUR": "XM", "USD": "US", "GBP": "GB", "JPY": "JP", "CHF": "CH"}


def fetch_csv(url: str, params: dict[str, str]) -> pd.DataFrame:
    """Return the CSV answer of a statistical web service."""
    response = requests.get(url, params=params, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    return pd.read_csv(io.StringIO(response.text), parse_dates=["TIME_PERIOD"])


def build_table(ecb: pd.DataFrame, bis: pd.DataFrame, currencies: tuple[str, ...]) -> pd.DataFrame:
    """One row per ECB date: published rates and the last policy rate known that day."""
    fx = ecb.pivot(index="TIME_PERIOD", columns="CURRENCY", values="OBS_VALUE")[list(currencies)]
    rates = bis.pivot(index="TIME_PERIOD", columns="REF_AREA", values="OBS_VALUE").ffill()
    # Until 2012 the ECB lists its holidays as dates without any value. A date with only some
    # values missing is kept, so that check_market_table stops on it.
    table = fx.sort_index().dropna(how="all").add_prefix("fx_")
    for currency in ("EUR", *currencies):
        # ffill only looks backwards: no future rate can enter a past row
        table[f"rate_{currency}"] = rates[AREAS[currency]].reindex(table.index, method="ffill")
    table.index.name = "date"
    return table


def download(currencies: tuple[str, ...], start: str, target: Path) -> pd.DataFrame:
    """Download, check and save the market data."""
    missing = [currency for currency in currencies if currency not in AREAS]
    if missing:
        raise ValueError(f"No BIS policy rate area defined for: {', '.join(missing)}")
    LOGGER.info("Downloading ECB reference rates for %s", ", ".join(currencies))
    ecb = fetch_csv(
        ECB_URL.format(currencies="+".join(currencies)),
        {"format": "csvdata", "detail": "dataonly", "startPeriod": start},
    )
    LOGGER.info("Downloading BIS policy rates")
    areas = "+".join(AREAS[currency] for currency in ("EUR", *currencies))
    # one month earlier, so that the first ECB date already has a policy rate
    bis_start = (pd.Timestamp(start) - pd.DateOffset(months=1)).date().isoformat()
    bis = fetch_csv(
        BIS_URL.format(areas=areas),
        {"format": "csv", "detail": "dataonly", "startPeriod": bis_start},
    )
    table = build_table(ecb, bis, currencies)
    check_market_table(table, currencies)
    target.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(target, lineterminator="\n")
    LOGGER.info("Saved %d days (last: %s) to %s", len(table), table.index[-1].date(), target)
    return table


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(Path("config.toml"))
    download(config.currencies, config.start, config.data_file)
