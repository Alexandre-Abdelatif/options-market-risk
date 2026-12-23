"""Monte Carlo pricer for European options, with two variance reduction methods."""

from dataclasses import dataclass

import numpy as np

from market_risk.black_scholes import option_sign

METHODS = ("plain", "antithetic", "control", "both")


@dataclass(frozen=True)
class MonteCarloPrice:
    """Estimate, standard error and 95% confidence interval."""

    price: float
    std_error: float

    @property
    def interval(self) -> tuple[float, float]:
        return self.price - 1.96 * self.std_error, self.price + 1.96 * self.std_error


def monte_carlo_price(
    kind: str,
    s: float,
    k: float,
    t: float,
    r: float,
    q: float,
    vol: float,
    n: int,
    seed: int,
    method: str = "both",
) -> MonteCarloPrice:
    """Price an option by simulating n values of the spot at maturity.

    antithetic: each normal draw z is used with -z, and each pair counts as one observation.
    control: the discounted spot at maturity has a known mean, its error corrects the estimate.
    """
    sign = option_sign(kind)
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if n < 4 or n % 2:
        raise ValueError("n must be an even number, at least 4")
    antithetic = method in ("antithetic", "both")
    draws = np.random.default_rng(seed).standard_normal(n // 2 if antithetic else n)
    z = np.concatenate([draws, -draws]) if antithetic else draws
    terminal = s * np.exp((r - q - 0.5 * vol**2) * t + vol * np.sqrt(t) * z)
    values = np.exp(-r * t) * np.maximum(sign * (terminal - k), 0.0)
    control = np.exp(-r * t) * terminal
    if antithetic:
        values = values.reshape(2, -1).mean(axis=0)
        control = control.reshape(2, -1).mean(axis=0)
    if method in ("control", "both"):
        beta = np.cov(values, control)[0, 1] / np.var(control, ddof=1)
        values = values - beta * (control - s * np.exp(-q * t))
    return MonteCarloPrice(float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values))))
