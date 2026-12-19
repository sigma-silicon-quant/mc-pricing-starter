"""Black-Scholes-Merton closed forms: prices and Greeks.

With :math:`F = S e^{(r-q)T}`,

.. math::
    d_1 = \\frac{\\ln(S/K) + (r - q + \\tfrac12\\sigma^2)T}{\\sigma\\sqrt T},\\qquad
    d_2 = d_1 - \\sigma\\sqrt T,

.. math::
    C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2),\\qquad
    P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1),\\qquad
    D = c\\,e^{-rT} N(d_2)

for the call, put and cash-or-nothing digital call (cash :math:`c`).
Theta is :math:`\\partial V/\\partial t = -\\partial V/\\partial T` (per year).
Vega and rho are per unit (not per 1%) change.

This module is the benchmark every Monte Carlo result in the package is
checked against, and it stays implemented in the student starter template.

References:
    - J. Hull, *Options, Futures, and Other Derivatives*, Ch. 15 and 19.
    - E. G. Haug, *The Complete Guide to Option Pricing Formulas* (2007), 1.1, 4.19.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from scipy.stats import norm

from mcpricer.exceptions import ValidationError

OptionKind = Literal["call", "put", "digital_call"]


@dataclass(frozen=True)
class Greeks:
    """First- and second-order sensitivities of an option price."""

    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def _d1_d2(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    dividend: float,
) -> tuple[float, float]:
    if spot <= 0 or strike <= 0 or maturity <= 0 or vol <= 0:
        raise ValidationError("spot, strike, maturity and vol must be positive")
    sqrt_t = math.sqrt(maturity)
    d1 = (math.log(spot / strike) + (rate - dividend + 0.5 * vol * vol) * maturity) / (vol * sqrt_t)
    return d1, d1 - vol * sqrt_t


def bs_price(
    kind: OptionKind,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    dividend: float = 0.0,
    cash: float = 1.0,
) -> float:
    """Black-Scholes price of a call, put or cash-or-nothing digital call."""
    d1, d2 = _d1_d2(spot, strike, maturity, rate, vol, dividend)
    df_r = math.exp(-rate * maturity)
    df_q = math.exp(-dividend * maturity)
    if kind == "call":
        return float(spot * df_q * norm.cdf(d1) - strike * df_r * norm.cdf(d2))
    if kind == "put":
        return float(strike * df_r * norm.cdf(-d2) - spot * df_q * norm.cdf(-d1))
    if kind == "digital_call":
        return float(cash * df_r * norm.cdf(d2))
    raise ValidationError(f"unknown option kind {kind!r}")


def bs_greeks(
    kind: OptionKind,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    dividend: float = 0.0,
    cash: float = 1.0,
) -> Greeks:
    """Closed-form delta, gamma, vega, theta and rho.

    Digital call (cash :math:`c`, :math:`D = c e^{-rT}N(d_2)`):

    .. math::
        \\Delta = \\frac{c e^{-rT} n(d_2)}{S\\sigma\\sqrt T},\\quad
        \\Gamma = -\\frac{c e^{-rT} n(d_2) d_1}{S^2\\sigma^2 T},\\quad
        \\mathcal V = -\\frac{c e^{-rT} n(d_2) d_1}{\\sigma}.
    """
    d1, d2 = _d1_d2(spot, strike, maturity, rate, vol, dividend)
    sqrt_t = math.sqrt(maturity)
    df_r = math.exp(-rate * maturity)
    df_q = math.exp(-dividend * maturity)
    pdf1 = float(norm.pdf(d1))
    pdf2 = float(norm.pdf(d2))
    n1, n2 = float(norm.cdf(d1)), float(norm.cdf(d2))

    if kind in ("call", "put"):
        gamma = df_q * pdf1 / (spot * vol * sqrt_t)
        vega = spot * df_q * pdf1 * sqrt_t
        common_theta = -spot * df_q * pdf1 * vol / (2.0 * sqrt_t)
        if kind == "call":
            delta = df_q * n1
            theta = common_theta + dividend * spot * df_q * n1 - rate * strike * df_r * n2
            rho = strike * maturity * df_r * n2
        else:
            delta = df_q * (n1 - 1.0)
            theta = (
                common_theta
                - dividend * spot * df_q * (1.0 - n1)
                + rate * strike * df_r * (1.0 - n2)
            )
            rho = -strike * maturity * df_r * (1.0 - n2)
        return Greeks(delta, gamma, vega, theta, rho)

    if kind == "digital_call":
        delta = cash * df_r * pdf2 / (spot * vol * sqrt_t)
        gamma = -cash * df_r * pdf2 * d1 / (spot**2 * vol**2 * maturity)
        vega = -cash * df_r * pdf2 * d1 / vol
        # d2 = a/(vol sqrt T) + b sqrt T / vol with a = ln(S/K), b = r - q - vol^2/2
        a = math.log(spot / strike)
        b = rate - dividend - 0.5 * vol * vol
        dd2_dt = -a / (2.0 * vol * maturity**1.5) + b / (2.0 * vol * sqrt_t)
        dv_dt = cash * df_r * (-rate * n2 + pdf2 * dd2_dt)
        theta = -dv_dt
        rho = cash * df_r * (-maturity * n2 + pdf2 * sqrt_t / vol)
        return Greeks(delta, gamma, vega, theta, rho)

    raise ValidationError(f"unknown option kind {kind!r}")


def implied_vol(
    price: float,
    kind: Literal["call", "put"],
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float = 0.0,
) -> float:
    """Black-Scholes implied volatility by Brent's method on ``[1e-4, 5]``.

    Raises:
        ValidationError: if ``price`` is outside the no-arbitrage bounds.
    """
    from scipy.optimize import brentq

    def f(v: float) -> float:
        return bs_price(kind, spot, strike, maturity, rate, v, dividend) - price

    lo, hi = 1e-4, 5.0
    if f(lo) > 0 or f(hi) < 0:
        raise ValidationError("price outside Black-Scholes no-arbitrage bounds")
    return float(brentq(f, lo, hi, xtol=1e-12))
