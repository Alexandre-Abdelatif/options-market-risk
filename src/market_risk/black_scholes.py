"""European options: price, Greeks and implied volatility.

Black-Scholes with a continuous yield q on the underlying. For a currency option q is the
foreign interest rate, and the formula is known as Garman-Kohlhagen.
s spot, k strike, t years, r domestic rate, q foreign rate, vol annual volatility.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq
from scipy.special import ndtr  # standard normal distribution function

MAX_VOL = 5.0


def option_sign(kind: str) -> int:
    """+1 for a call, -1 for a put."""
    if kind not in ("call", "put"):
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
    return 1 if kind == "call" else -1


def _d1_d2(s: ArrayLike, k: float, t: float, r: float, q: float, vol: float):
    if np.any(np.less_equal(s, 0)) or k <= 0:
        raise ValueError("Spot and strike must be positive")
    if t <= 0 or vol <= 0:
        raise ValueError("Maturity and volatility must be positive")
    d1 = (np.log(np.divide(s, k)) + (r - q + 0.5 * vol**2) * t) / (vol * np.sqrt(t))
    return d1, d1 - vol * np.sqrt(t)


def price(kind: str, s: ArrayLike, k: float, t: float, r: float, q: float, vol: float):
    """Price of a European option on one unit of the underlying. s can be an array."""
    sign = option_sign(kind)
    d1, d2 = _d1_d2(s, k, t, r, q, vol)
    return sign * (s * np.exp(-q * t) * ndtr(sign * d1) - k * np.exp(-r * t) * ndtr(sign * d2))


@dataclass(frozen=True)
class Greeks:
    """Sensitivities for one unit of the underlying."""

    delta: float  # change in price for +1 in the spot
    gamma: float  # change in delta for +1 in the spot
    vega: float  # for +1.00 (100 points) of volatility
    theta: float  # per year
    rho: float  # for +1.00 in the domestic rate
    rho_foreign: float  # for +1.00 in the foreign rate


def greeks(kind: str, s: float, k: float, t: float, r: float, q: float, vol: float) -> Greeks:
    """Analytic Greeks."""
    sign = option_sign(kind)
    d1, d2 = _d1_d2(s, k, t, r, q, vol)
    density = np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi)
    discounted_spot, discounted_strike = s * np.exp(-q * t), k * np.exp(-r * t)
    return Greeks(
        delta=float(sign * np.exp(-q * t) * ndtr(sign * d1)),
        gamma=float(np.exp(-q * t) * density / (s * vol * np.sqrt(t))),
        vega=float(discounted_spot * density * np.sqrt(t)),
        theta=float(
            -discounted_spot * density * vol / (2 * np.sqrt(t))
            - sign * r * discounted_strike * ndtr(sign * d2)
            + sign * q * discounted_spot * ndtr(sign * d1)
        ),
        rho=float(sign * t * discounted_strike * ndtr(sign * d2)),
        rho_foreign=float(-sign * t * discounted_spot * ndtr(sign * d1)),
    )


def implied_vol(
    kind: str, target: float, s: float, k: float, t: float, r: float, q: float
) -> float:
    """Volatility that gives back the target price, found with Brent's method."""
    sign = option_sign(kind)
    discounted_spot, discounted_strike = s * np.exp(-q * t), k * np.exp(-r * t)
    lowest = max(sign * (discounted_spot - discounted_strike), 0.0)
    highest = discounted_spot if kind == "call" else discounted_strike
    if not lowest < target < highest:
        raise ValueError(
            f"Price {target:.6g} is outside the no-arbitrage range ({lowest:.6g}, {highest:.6g})"
        )

    def error(vol: float) -> float:
        # in units of the strike, so that the tolerance suits any currency
        return float(price(kind, s, k, t, r, q, vol) - target) / k

    if error(MAX_VOL) < 0:
        raise ValueError(f"The implied volatility is above {MAX_VOL:.0%}")
    return float(brentq(error, 1e-6, MAX_VOL, xtol=1e-12))
