"""M1: closed-form Black-Scholes prices and Greeks (provided: this module ships implemented)."""

from __future__ import annotations

import math

import pytest

from mcpricer.analytic.black_scholes import bs_greeks, bs_price, implied_vol

pytestmark = [pytest.mark.m1, pytest.mark.provided]

CASES = [
    # spot, strike, T, r, vol, q
    (100.0, 100.0, 1.0, 0.05, 0.20, 0.00),
    (100.0, 80.0, 0.25, 0.03, 0.30, 0.01),
    (100.0, 130.0, 2.0, 0.01, 0.15, 0.02),
]


def test_known_value_hull_example() -> None:
    # Hull, Example 15.6: S=42, K=40, r=10%, sigma=20%, T=0.5 -> c=4.76, p=0.81
    assert bs_price("call", 42, 40, 0.5, 0.1, 0.2) == pytest.approx(4.7594, abs=1e-4)
    assert bs_price("put", 42, 40, 0.5, 0.1, 0.2) == pytest.approx(0.8086, abs=1e-4)


@pytest.mark.parametrize("s,k,t,r,v,q", CASES)
def test_put_call_parity_analytic(
    s: float, k: float, t: float, r: float, v: float, q: float
) -> None:
    c = bs_price("call", s, k, t, r, v, q)
    p = bs_price("put", s, k, t, r, v, q)
    assert c - p == pytest.approx(s * math.exp(-q * t) - k * math.exp(-r * t), abs=1e-12)


@pytest.mark.parametrize("kind", ["call", "put", "digital_call"])
@pytest.mark.parametrize("s,k,t,r,v,q", CASES)
def test_greeks_match_finite_differences(
    kind: str, s: float, k: float, t: float, r: float, v: float, q: float
) -> None:
    g = bs_greeks(kind, s, k, t, r, v, q)  # type: ignore[arg-type]

    def p(**kw: float) -> float:
        args = dict(spot=s, strike=k, maturity=t, rate=r, vol=v, dividend=q)
        args.update(kw)
        return bs_price(kind, **args)  # type: ignore[arg-type]

    h = 1e-4
    assert g.delta == pytest.approx((p(spot=s + h) - p(spot=s - h)) / (2 * h), rel=1e-5, abs=1e-8)
    assert g.gamma == pytest.approx(
        (p(spot=s + 1e-2) - 2 * p() + p(spot=s - 1e-2)) / 1e-4, rel=1e-3, abs=1e-6
    )
    assert g.vega == pytest.approx((p(vol=v + h) - p(vol=v - h)) / (2 * h), rel=1e-5, abs=1e-8)
    assert g.rho == pytest.approx((p(rate=r + h) - p(rate=r - h)) / (2 * h), rel=1e-5, abs=1e-8)
    assert g.theta == pytest.approx(
        -(p(maturity=t + h) - p(maturity=t - h)) / (2 * h), rel=1e-5, abs=1e-8
    )


def test_digital_is_minus_call_strike_derivative() -> None:
    # Cash-or-nothing call = -dC/dK
    s, k, t, r, v = 100.0, 105.0, 1.0, 0.03, 0.25
    h = 1e-4
    dc_dk = (bs_price("call", s, k + h, t, r, v) - bs_price("call", s, k - h, t, r, v)) / (2 * h)
    assert bs_price("digital_call", s, k, t, r, v) == pytest.approx(-dc_dk, rel=1e-6)


def test_implied_vol_round_trip() -> None:
    price = bs_price("call", 100, 110, 0.75, 0.02, 0.27)
    assert implied_vol(price, "call", 100, 110, 0.75, 0.02) == pytest.approx(0.27, abs=1e-10)
