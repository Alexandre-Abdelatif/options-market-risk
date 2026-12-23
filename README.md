# Option pricing and market risk of a currency portfolio

[![tests](https://github.com/Alexandre-Abdelatif/options-market-risk/actions/workflows/tests.yml/badge.svg)](https://github.com/Alexandre-Abdelatif/options-market-risk/actions/workflows/tests.yml)

## The question

An investor who counts in euros holds dollars, pounds and yen, has a loan in Swiss francs, and uses
three currency options. How much can this portfolio lose in one day, and which Value at Risk (VaR)
model is reliable enough to set a daily loss limit?

The portfolio is an example built for this project. The market data are real: 7,163 days of European
Central Bank reference rates, from January 1999 to 22 December 2026.

## The answer

On 22 December 2026 the portfolio is worth 1,574,100 EUR.

| | With the options | Without the options |
|---|---:|---:|
| One-day VaR, 99%, historical | 11,975 EUR | 13,915 EUR |
| One-day Expected Shortfall, 99%, historical | 19,196 EUR | 24,705 EUR |

Each model was then tested on 6,662 days, from December 2000 to December 2026. A 99% VaR should be
exceeded on 1% of the days, about 67 times, and the exceptions should not come in groups.

| 99% VaR model | Exceptions | Expected | Joint test, p-value | Result at 5% | Worst year |
|---|---:|---:|---:|---|---:|
| Historical, 500 days | 79 | 66.6 | 0.076 | not rejected | 15 |
| Parametric (delta-normal) | 86 | 66.6 | 0.024 | rejected | 16 |
| Monte Carlo | 86 | 66.6 | 0.024 | rejected | 15 |
| Monte Carlo, EWMA volatility | 97 | 66.6 | 0.001 | rejected | 7 |

At 97.5%, none of the four models is rejected.

![Daily P&L and VaR](docs/backtest.png)

![Exceptions per year](docs/exceptions_per_year.png)

**Recommendation**

1. **Use the historical VaR for the daily limit.** It is the only model that is not rejected at 99%.
   The margin is small: it is rejected on the first half of the period taken alone, and with a
   window of 250 or 1,000 days instead of 500.
2. **Add an alert based on recent volatility.** The historical VaR reacts slowly: 15 of its 79
   exceptions are in 2008. When the EWMA VaR of the day is above the historical VaR (30% of the
   days), the limit is exceeded on 2.9% of the days, against 0.4% on the other days. The gap is
   similar in both halves of the period. On alert days the limit should be reviewed.
3. **Limit the franc loan with a stress test, not with the VaR.** If the moves of 15 January 2015
   happened again, when the Swiss central bank dropped its exchange rate floor, the portfolio would
   lose 76,541 EUR, 6.4 times the VaR. The options do not protect against this move.

## How to run it

Python 3.12 or later is needed.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m market_risk            # every result, in about two minutes
```

The results go to `output/`: an Excel report and the two charts. A copy is in `docs/`, see
[market_risk_report.xlsx](docs/market_risk_report.xlsx). All the settings and the portfolio are in
[config.toml](config.toml).

```bash
python -m market_risk.download   # optional: refresh the market data (the results will change)
pip install -r requirements-dev.txt
pytest                           # synthetic data only, no download
ruff check .
```

## How it works

| File in `src/market_risk` | Role |
|---|---|
| `download.py`, `data.py` | ECB and BIS data, checks, returns and volatilities |
| `black_scholes.py` | Price, Greeks and implied volatility of European options |
| `monte_carlo.py` | Simulated price, confidence interval, antithetic draws and control variate |
| `portfolio.py` | Value and Greeks of the positions, profit or loss under a scenario |
| `var.py` | Historical, parametric and Monte Carlo VaR and Expected Shortfall |
| `backtest.py` | Rolling backtest, Kupiec and Christoffersen tests, alert |
| `analysis.py`, `report.py`, `charts.py` | Tables, checks, Excel report with openpyxl, charts |

- The options are priced again in full in every historical and Monte Carlo scenario. The parametric
  model only uses their delta.
- **No look-ahead.** The VaR of a day uses data up to the evening before. A test changes all the
  future data and verifies that the VaR does not move.
- **Checks.** Prices and Greeks agree with QuantLib, a textbook example, finite differences,
  put-call parity and the Monte Carlo pricer. The two variance reduction methods together divide the
  Monte Carlo variance by 3 to 26 depending on the option. The Kupiec test gives the regions
  published in his 1995 paper. In the Excel report, live formulas recompute the historical VaR.

The formulas, the choices and the rejected alternatives are in
[docs/methodology.md](docs/methodology.md).

## Limits

- There is no free source of option quotes. The volatility of the options is the volatility of the
  last 60 days, not a market price. The implied volatility solver is tested, but it is not applied to
  market quotes.
- The VaR covers exchange rates only. Volatility and interest rates stay fixed for one day. One point
  of volatility is worth about 609 EUR for the portfolio.
- ECB rates are one fixing per day. They are not prices at which one can trade.
- The backtest keeps the same portfolio every day, with new three-month options near the spot.
- The model and the alert were chosen on the same history that measures them, so the
  recommendation should be confirmed on new data.

Possible next steps: Student or filtered historical scenarios, implied volatilities as a risk factor,
and a formal backtest of the Expected Shortfall.

## Data and licence

- Exchange rates: European Central Bank, euro foreign exchange reference rates.
- Policy rates: Bank for International Settlements, central bank policy rates.

Details and changes made to the data are in [data/README.md](data/README.md). The code is under the
MIT licence.

## Résumé en français

Ce projet valorise des options de change européennes et mesure le risque d'un portefeuille en euros.
Il calcule les prix Black-Scholes et Monte-Carlo, les grecques, la VaR et l'Expected Shortfall à un jour.
Quatre modèles de VaR sont testés sur 6 662 jours réels avec les tests de Kupiec et de Christoffersen.
À 99 %, seule la VaR historique n'est pas rejetée (79 dépassements pour 67 attendus), avec une marge faible.
Elle réagit lentement aux crises : une alerte de volatilité et un stress test sur le franc la complètent.
