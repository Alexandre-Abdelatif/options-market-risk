# Market data

`market_data.csv` is written by `python -m market_risk.download`. The committed version was
downloaded on 23 December 2026 and stops on 22 December 2026.

| Columns | Content | Source |
|---|---|---|
| `fx_USD`, `fx_GBP`, `fx_JPY`, `fx_CHF` | Units of foreign currency for one euro, as published | European Central Bank, data set EXR, series `D.<currency>.EUR.SP00.A` |
| `rate_EUR`, `rate_USD`, `rate_GBP`, `rate_JPY`, `rate_CHF` | Central bank policy rate, percent per year | Bank for International Settlements, data set WS_CBPOL |

Changes made: dates without any published exchange rate (holidays) are removed. The policy rate of a
day is the last value available on or before that day.

Conditions: the ECB allows free reuse of its statistics if the source is quoted and changes are
stated ([ECB notice](https://www.ecb.europa.eu/services/using-our-site/disclaimer/html/index.en.html)).
The BIS allows use of its statistics if it is quoted as the source
([BIS terms](https://data.bis.org/help/legal)). Neither institution endorses this project. The MIT
licence of the repository covers the code, not these data. The ECB publishes its rates for information
only and discourages their use for transactions.
