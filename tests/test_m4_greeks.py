"""M4: Greeks by bump-and-revalue (CRN), pathwise and likelihood ratio."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mcpricer.analytic.black_scholes import bs_greeks
from mcpricer.exceptions import UnsupportedError
from mcpricer.greeks import bump_and_revalue, likelihood_ratio, pathwise
from mcpricer.models.gbm import GBM
from mcpricer.payoffs import (
    ArithmeticAsianCall,
    CashOrNothingCall,
    EuropeanCall,
    EuropeanPut,
    GeometricAsianCall,
    UpAndOutCall,
)
from tests.conftest import within_se

pytestmark = pytest.mark.m4

S, R, V, Q, T = 100.0, 0.05, 0.2, 0.01, 1.0
MODEL = GBM(S, R, V, Q)
N = 200_000
MONTHLY = tuple(float(x) for x in np.linspace(0, 1, 13)[1:])


@pytest.mark.parametrize(
    "kind,payoff", [("call", EuropeanCall(105, T)), ("put", EuropeanPut(95, T))]
)
def test_pathwise_delta_vega_european(kind: str, payoff: EuropeanCall) -> None:
    g = bs_greeks(kind, S, payoff.strike, T, R, V, Q)  # type: ignore[arg-type]
    d = pathwise(MODEL, payoff, "spot", N, 31)
    v = pathwise(MODEL, payoff, "vol", N, 31)
    assert within_se(d.value, g.delta, d.stderr)
    assert within_se(v.value, g.vega, v.stderr)


@pytest.mark.parametrize("payoff", [EuropeanCall(105, T), CashOrNothingCall(105, T)])
def test_likelihood_ratio_delta_vega(payoff: EuropeanCall | CashOrNothingCall) -> None:
    kind = "call" if isinstance(payoff, EuropeanCall) else "digital_call"
    g = bs_greeks(kind, S, 105, T, R, V, Q)  # type: ignore[arg-type]
    d = likelihood_ratio(MODEL, payoff, "spot", N, 32)
    v = likelihood_ratio(MODEL, payoff, "vol", N, 32)
    assert within_se(d.value, g.delta, d.stderr)
    assert within_se(v.value, g.vega, v.stderr)


def test_pathwise_digital_delta_is_identically_zero() -> None:
    d = pathwise(MODEL, CashOrNothingCall(105, T), "spot", 10_000, 33)
    true = bs_greeks("digital_call", S, 105, T, R, V, Q).delta
    assert d.value == 0.0 and d.stderr == 0.0
    assert true > 0.01  # ... while the true delta is clearly non-zero


def test_bump_crn_european_delta_gamma_vega() -> None:
    call = EuropeanCall(100, T)
    g = bs_greeks("call", S, 100, T, R, V, Q)
    d = bump_and_revalue(MODEL, call, "spot", 0.5, N, 34)
    gm = bump_and_revalue(MODEL, call, "spot", 2.0, N, 34, second_order=True)
    v = bump_and_revalue(MODEL, call, "vol", 0.005, N, 34)
    # central-difference bias is O(h^2) and negligible at these bumps vs the SE
    assert within_se(d.value, g.delta, d.stderr)
    assert within_se(gm.value, g.gamma, gm.stderr)
    assert within_se(v.value, g.vega, v.stderr)


def test_crn_beats_independent_bumps() -> None:
    call = EuropeanCall(100, T)
    crn = bump_and_revalue(MODEL, call, "spot", 0.5, N, 35, crn=True)
    ind = bump_and_revalue(MODEL, call, "spot", 0.5, N, 35, crn=False)
    assert ind.stderr > 20 * crn.stderr


def test_bump_crn_digital_delta() -> None:
    dig = CashOrNothingCall(105, T)
    true = bs_greeks("digital_call", S, 105, T, R, V, Q).delta
    est = bump_and_revalue(MODEL, dig, "spot", 2.0, N, 36)
    # bias at h=2 is O(h^2 * third derivative): check it is small relative to the value
    assert abs(est.value - true) < 3 * est.stderr + 0.02 * abs(true)


def test_digital_bump_noise_grows_as_bump_shrinks() -> None:
    dig = CashOrNothingCall(105, T)
    se = [bump_and_revalue(MODEL, dig, "spot", h, N, 37).stderr for h in (4.0, 1.0, 0.25)]
    assert se[0] < se[1] < se[2]
    # Var ~ 1/h: quartering h roughly doubles the SE
    assert 1.5 < se[2] / se[1] < 2.7


def test_asian_pathwise_matches_bump_crn() -> None:
    for payoff in (ArithmeticAsianCall(100, MONTHLY), GeometricAsianCall(100, MONTHLY)):
        for param, h in (("spot", 0.5), ("vol", 0.005)):
            pw = pathwise(MODEL, payoff, param, N, 38)  # type: ignore[arg-type]
            bp = bump_and_revalue(MODEL, payoff, param, h, N, 39)
            assert within_se(pw.value, bp.value, math.hypot(pw.stderr, bp.stderr))


def test_pathwise_barrier_unsupported() -> None:
    with pytest.raises(UnsupportedError):
        pathwise(MODEL, UpAndOutCall(100, 130, MONTHLY), "spot", 1_000, 0)
