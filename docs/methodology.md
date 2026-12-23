# Methodology

All figures come from `python -m market_risk` with the committed data, valuation date
22 December 2026. The settings are in `config.toml`.

## 1. Data

- **Spot.** ECB reference rates for USD, GBP, JPY and CHF, one value per working day since
  January 1999. The ECB publishes foreign currency per euro. The code uses the inverse, the price in
  euros of one unit of foreign currency, because the portfolio is valued in euros.
- **Interest rates.** BIS central bank policy rates. The value of a day is the last one published on
  or before that day. They are used as continuously compounded three-month rates. This is an
  approximation, with little effect on a one-day loss.
- **Volatility.** Standard deviation of the last 60 daily returns, multiplied by the square root
  of 252. It replaces the implied volatility, because no free and reusable source of option quotes
  was found.

Why currencies and not shares: FRED, the main free source examined for share indices, forbids storing
its content, and the index series it shows belong to private owners. The ECB allows reuse with
attribution, so the results can be reproduced from the repository alone.

The program stops with a message if a value is missing, a date is duplicated, there is a gap of more
than 10 days, or a rate moves by more than 25% in one day.

## 2. Portfolio

Balances of 1,000,000 USD, 500,000 GBP and 100,000,000 JPY, a loan of 500,000 CHF, and three
three-month options:

- long put on 1,000,000 USD, strike 98% of the spot: protection against a fall of the dollar;
- short call on 500,000 GBP, strike 102%: a premium is received, the gain on the pound is capped;
- short put on 100,000,000 JPY, strike 97%: a premium is received, the loss on the yen is larger.

The portfolio was fixed before looking at any risk result. It mixes bought and sold options so that
the Greeks do not all have the same sign.

## 3. Pricing

**Formula.** Black-Scholes with the foreign rate as a continuous yield (Garman-Kohlhagen):

    call = S exp(-q T) N(d1) - K exp(-r T) N(d2)
    d1 = [ln(S / K) + (r - q + vol^2 / 2) T] / (vol sqrt(T)),   d2 = d1 - vol sqrt(T)

S is the spot in euros, r the euro rate, q the foreign rate. The Greeks are the analytic derivatives.

**Implied volatility.** Brent's method between 0.0001% and 500%. A price outside the no-arbitrage
bounds is refused.

**Monte Carlo.** 100,000 simulated spots at maturity, 95% confidence interval.

- Antithetic draws: each draw z is used with -z. The standard error is computed on the pairs, because
  the two values of a pair are not independent.
- Control variate: the mean of the discounted spot at maturity is known, S exp(-q T). The error made
  on it corrects the option price.

| Option | Formula (EUR) | Monte Carlo (EUR) | 95% interval | Variance divided by |
|---|---:|---:|---|---:|
| Long USD put 98% | 4,109.27 | 4,115.83 | 4,104.78 to 4,126.89 | 26.0 |
| Short GBP call 102% | 174.47 | 172.29 | 168.86 to 175.72 | 3.5 |
| Short JPY put 97% | 1,164.11 | 1,159.86 | 1,153.96 to 1,165.77 | 16.9 |

The gain is lowest for the option furthest from the money: its payoff is almost always zero, so the
spot explains little of it.

## 4. VaR and Expected Shortfall

Horizon of one day, levels 97.5% and 99%, window of 500 days. Losses are reported as positive numbers.
Only the exchange rates move. Strikes, maturities, rates and volatilities stay fixed.

| Model | Scenarios | Options |
|---|---|---|
| Historical | the 500 past daily returns, all currencies on the same day | full repricing |
| Parametric | normal, equally weighted covariance | delta only |
| Monte Carlo | 10,000 normal draws, equally weighted covariance | full repricing |
| Monte Carlo EWMA | 10,000 normal draws, covariance with a decay of 0.94 | full repricing |

- The mean daily return is set to zero in the normal models. It is small compared with the volatility
  and badly estimated on 500 days.
- The decay of 0.94 is the RiskMetrics value. It was not optimised.
- The same normal draws are used on every date, so that the VaR does not move because of the draws.
  With 20 different seeds, the 99% Monte Carlo VaR of the valuation date has a mean of 11,193 EUR and
  a standard deviation of 228 EUR.

## 5. Backtest

For each day t from December 2000, the VaR is computed with data up to t. It is compared with the P&L
obtained by repricing the portfolio of day t with the spots of day t+1. This is a hypothetical P&L:
no trade, no change in volatility, no passage of time. The options are renewed each day with the same
strike in percent and the same maturity.

- **Kupiec**: is the number of exceptions compatible with the level?
- **Christoffersen, independence**: is an exception more likely just after another one?
- **Conditional coverage**: both together. A model passes if no p-value is below 5%.

At 99%, on the whole period, only the historical model passes. The result is fragile:

| Historical VaR, 99% | Exceptions | Expected | Joint p-value | Passes the three tests |
|---|---:|---:|---:|---|
| Whole period, window 500 | 79 | 66.6 | 0.076 | yes |
| 2000-12 to 2013-12, window 500 | 45 | 33.3 | 0.012 | no |
| 2013-12 to 2026-12, window 500 | 34 | 33.3 | 0.699 | yes |
| Window 250, common days | 96 | 61.6 | 0.0001 | no |
| Window 500, common days | 74 | 61.6 | 0.062 | yes |
| Window 1,000, common days | 53 | 61.6 | 0.021 | no (independence) |

The models with normal returns have too many exceptions at 99% because real returns have fatter tails.
On the days of an exception, their losses are 13 to 14% larger than their Expected Shortfall. For the
historical model the losses are 2% smaller. This is a simple comparison, not a formal test.

The independence test only looks at two consecutive days. It does not see that 15 exceptions of the
historical model fall in the same year, which is why the count per year is also reported.

**Alert.** The EWMA model has too many exceptions but reacts quickly. The table compares the days when
its VaR is above the historical VaR with the other days.

| Period | Exception rate with alert | Exception rate without alert | Share of days with alert |
|---|---:|---:|---:|
| 2000-12 to 2013-12 | 3.3% | 0.4% | 34% |
| 2013-12 to 2026-12 | 2.5% | 0.5% | 27% |

## 6. Independent checks

- Prices and the six Greeks agree with QuantLib to at least eight digits, on five options (tests).
- Hull's textbook example gives 4.76 for the call and 0.81 for the put.
- Greeks agree with central finite differences, prices respect put-call parity to rounding error.
- Without options, the Monte Carlo VaR agrees with the parametric formula (tests).
- The acceptance regions of the Kupiec test are those of the 1995 paper (tests).
- The sheet "Scenarios" of the report recomputes the historical VaR and Expected Shortfall with Excel
  formulas.

## 7. Alternatives rejected

- **Volatility-scaled historical simulation.** It divides each past return by the volatility expected
  that day. The franc was held almost fixed until January 2015: the move of 15 January 2015 was about
  230 times the EWMA volatility of the day before. Scaled to a normal volatility, this single day
  would give absurd losses for two years.
- **Student distribution or GARCH.** Better suited to the data, but more parameters to estimate and
  explain. This is a natural next step.
- **Delta-gamma approximation.** Not needed: with three European options, full repricing is fast.
- **Ten-day VaR with the square root of time.** Returns are not independent, and the options are not
  linear.

## 8. Limits

- Volatility risk is measured by the vega and by a stress of +5 points, not by the VaR.
- Real implied volatilities include a premium and a smile. The option prices are therefore indicative.
- The historical VaR only knows the last 500 days. It cannot foresee an event such as January 2015.
- Several models, levels and windows are compared on one history. A p-value just above 5% is weak
  evidence.
