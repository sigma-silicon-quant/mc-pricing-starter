"""M2: payoff classes, discrete monitoring and model/payoff separation."""

from __future__ import annotations

import numpy as np
import pytest

from mcpricer.analytic.asian_geometric import geometric_asian_call
from mcpricer.analytic.black_scholes import bs_price
from mcpricer.engine import MonteCarloEngine
from mcpricer.models.gbm import GBM
from mcpricer.payoffs import (
    ArithmeticAsianCall,
    CashOrNothingCall,
    EuropeanCall,
    EuropeanPut,
    GeometricAsianCall,
    Payoff,
    UpAndOutCall,
)
from tests.conftest import within_se

pytestmark = pytest.mark.m2

MONTHLY = tuple(float(x) for x in np.linspace(0, 1, 13)[1:])
MODEL = GBM(100.0, 0.05, 0.2, 0.01)


def all_payoffs() -> list[Payoff]:
    return [
        EuropeanCall(100, 1.0),
        EuropeanPut(100, 1.0),
        CashOrNothingCall(100, 1.0),
        ArithmeticAsianCall(100, MONTHLY),
        GeometricAsianCall(100, MONTHLY),
        UpAndOutCall(100, 130, MONTHLY),
    ]


@pytest.mark.parametrize("payoff", all_payoffs(), ids=lambda p: type(p).__name__)
def test_payoff_shape_dtype_and_sign(payoff: Payoff) -> None:
    times = payoff.time_grid()
    paths = MODEL.simulate(2_000, times, 0)
    out = payoff(paths, times)
    assert out.shape == (2_000,)
    assert out.dtype == np.float64
    assert np.all(out >= 0.0)
    assert times[0] == 0.0 and times[-1] == pytest.approx(payoff.maturity)


@pytest.mark.parametrize("payoff", all_payoffs(), ids=lambda p: type(p).__name__)
def test_engine_accepts_any_payoff(payoff: Payoff) -> None:
    # Heston x every payoff is covered in test_m5_heston.py
    res = MonteCarloEngine(2_000, 1).price(MODEL, payoff)
    assert np.isfinite(res.price) and res.stderr >= 0.0 and res.n_paths == 2_000


def test_digital_vs_black_scholes() -> None:
    res = MonteCarloEngine(200_000, 11).price(MODEL, CashOrNothingCall(105, 1.0, cash=10.0))
    target = bs_price("digital_call", 100, 105, 1.0, 0.05, 0.2, 0.01, cash=10.0)
    assert within_se(res.price, target, res.stderr)


@pytest.mark.parametrize("strike", [90.0, 100.0, 110.0])
def test_geometric_asian_vs_closed_form(strike: float) -> None:
    res = MonteCarloEngine(200_000, 12).price(MODEL, GeometricAsianCall(strike, MONTHLY))
    target = geometric_asian_call(100, strike, np.asarray(MONTHLY), 0.05, 0.2, 0.01)
    assert within_se(res.price, target, res.stderr)


def test_geometric_asian_irregular_grid() -> None:
    grid = (0.1, 0.15, 0.4, 0.9, 1.3)
    res = MonteCarloEngine(200_000, 13).price(MODEL, GeometricAsianCall(100, grid))
    target = geometric_asian_call(100, 100, np.asarray(grid), 0.05, 0.2, 0.01)
    assert within_se(res.price, target, res.stderr)


def test_arithmetic_dominates_geometric_pathwise() -> None:
    times = ArithmeticAsianCall(100, MONTHLY).time_grid()
    paths = MODEL.simulate(10_000, times, 2)
    a = ArithmeticAsianCall(100, MONTHLY)(paths, times)
    g = GeometricAsianCall(100, MONTHLY)(paths, times)
    assert np.all(a >= g - 1e-12)


def test_barrier_below_vanilla_and_monotone_in_barrier() -> None:
    times = UpAndOutCall(100, 120, MONTHLY).time_grid()
    paths = MODEL.simulate(20_000, times, 3)
    vanilla = EuropeanCall(100, 1.0)(paths, times)
    prev = np.zeros(paths.shape[0])
    for h in (105.0, 115.0, 130.0, 160.0, 250.0):
        knock = UpAndOutCall(100, h, MONTHLY)(paths, times)
        assert np.all(knock <= vanilla + 1e-12)
        assert np.all(knock >= prev - 1e-12)  # monotone non-decreasing in H, path by path
        prev = knock


def test_barrier_very_high_equals_vanilla() -> None:
    engine = MonteCarloEngine(50_000, 4)
    v = engine.price(MODEL, EuropeanCall(100, 1.0))
    # same seed but the barrier uses a 12-date grid: compare to vanilla on that grid
    b = engine.price(MODEL, UpAndOutCall(100, 1e6, MONTHLY))
    assert within_se(b.price, bs_price("call", 100, 100, 1, 0.05, 0.2, 0.01), b.stderr)
    assert within_se(v.price, b.price, (v.stderr**2 + b.stderr**2) ** 0.5)


def test_barrier_rebate_paid_when_knocked_out() -> None:
    payoff = UpAndOutCall(100, 100.0001, MONTHLY, rebate=5.0)
    times = payoff.time_grid()
    paths = MODEL.simulate(5_000, times, 5)
    out = payoff(paths, times)
    knocked = paths[:, 1:].max(axis=1) >= 100.0001
    assert np.all(out[knocked] == 5.0)
