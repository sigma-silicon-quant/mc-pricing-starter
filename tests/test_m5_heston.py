"""M5: Heston (full-truncation Euler) vs characteristic-function prices; Numba kernels."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mcpricer.analytic.black_scholes import bs_price
from mcpricer.analytic.heston_cf import heston_call, heston_put
from mcpricer.engine import MonteCarloEngine, summarise
from mcpricer.exceptions import UnsupportedError
from mcpricer.greeks import bump_and_revalue, likelihood_ratio
from mcpricer.models.gbm import GBM
from mcpricer.models.heston import Heston
from mcpricer.payoffs import (
    ArithmeticAsianCall,
    CashOrNothingCall,
    EuropeanCall,
    EuropeanPut,
    GeometricAsianCall,
    Payoff,
    UpAndOutCall,
)
from mcpricer.variance_reduction import GeometricAsianCV
from tests.conftest import within_se

pytestmark = pytest.mark.m5

PARAMS = dict(spot=100.0, rate=0.03, v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.7)
CF_ARGS = (0.03, 0.04, 2.0, 0.04, 0.3, -0.7)
MONTHLY = tuple(float(x) for x in np.linspace(0, 1, 13)[1:])


def test_cf_reduces_to_black_scholes_when_vol_of_vol_vanishes() -> None:
    # With rho != 0 the price moves at first order in xi (skew), so the limit is
    # checked at rho = 0, where the correction is O(xi^2).
    for k in (80.0, 100.0, 125.0):
        h = heston_call(100, k, 1.0, 0.05, 0.04, 2.0, 0.04, 1e-4, 0.0)
        assert h == pytest.approx(bs_price("call", 100, k, 1.0, 0.05, 0.2), abs=1e-6)


def test_cf_put_call_parity_and_known_value() -> None:
    c = heston_call(100, 100, 1.0, *CF_ARGS)
    p = heston_put(100, 100, 1.0, *CF_ARGS)
    assert c - p == pytest.approx(100 - 100 * math.exp(-0.03), abs=1e-10)
    # negative rho skews the smile: OTM put vol > OTM call vol
    from mcpricer.analytic.black_scholes import implied_vol

    iv_lo = implied_vol(heston_put(100, 80, 1.0, *CF_ARGS), "put", 100, 80, 1.0, 0.03)
    iv_hi = implied_vol(heston_call(100, 120, 1.0, *CF_ARGS), "call", 100, 120, 1.0, 0.03)
    assert iv_lo > iv_hi


def test_heston_mc_vs_cf_strike_strip() -> None:
    model = Heston(**PARAMS, steps_per_year=100, backend="numba")
    times = np.array([0.0, 1.0])
    paths = model.simulate(200_000, times, 51)
    df = model.discount(1.0)
    for k in (80.0, 90.0, 100.0, 110.0, 120.0):
        mean, se, _, _ = summarise(df * np.maximum(paths[:, -1] - k, 0.0), False)
        assert within_se(mean, heston_call(100, k, 1.0, *CF_ARGS), se), k


def test_heston_forward_is_martingale() -> None:
    model = Heston(**PARAMS, steps_per_year=50)
    s_t = model.simulate(100_000, [0.0, 0.5, 1.0], 52)[:, -1]
    assert within_se(s_t.mean(), model.forward(1.0), s_t.std(ddof=1) / math.sqrt(s_t.size))


def test_heston_grid_refinement() -> None:
    model = Heston(**PARAMS, steps_per_year=10)
    grid, keep = model.simulation_grid(np.array([0.0, 0.25, 1.0]))
    assert keep.tolist() == [0, 3, 11]
    np.testing.assert_allclose(grid[keep], [0.0, 0.25, 1.0])
    assert np.max(np.diff(grid)) <= 0.1 + 1e-12


def test_heston_paths_shape_and_positivity() -> None:
    model = Heston(**PARAMS, steps_per_year=24)
    paths = model.simulate(1_000, [0.0, 0.5, 1.0], 0)
    assert paths.shape == (1_000, 3) and paths.dtype == np.float64
    assert np.all(paths > 0) and np.all(paths[:, 0] == 100.0)


@pytest.mark.parametrize(
    "payoff",
    [
        EuropeanCall(100, 1.0),
        EuropeanPut(100, 1.0),
        CashOrNothingCall(100, 1.0),
        ArithmeticAsianCall(100, MONTHLY),
        GeometricAsianCall(100, MONTHLY),
        UpAndOutCall(100, 130, MONTHLY),
    ],
    ids=lambda p: type(p).__name__,
)
def test_engine_prices_heston_with_any_payoff(payoff: Payoff) -> None:
    res = MonteCarloEngine(2_000, 1).price(Heston(**PARAMS, steps_per_year=24), payoff)
    assert np.isfinite(res.price) and res.stderr > 0.0


def test_numba_matches_numpy_bit_for_bit_gbm() -> None:
    times = np.linspace(0, 1, 13)
    a = GBM(100, 0.05, 0.2).simulate(5_000, times, 9)
    b = GBM(100, 0.05, 0.2, backend="numba").simulate(5_000, times, 9)
    np.testing.assert_allclose(a, b, rtol=1e-12)


def test_numba_matches_numpy_heston() -> None:
    times = np.array([0.0, 0.3, 1.0])
    a = Heston(**PARAMS, steps_per_year=40).simulate(5_000, times, 9)
    b = Heston(**PARAMS, steps_per_year=40, backend="numba").simulate(5_000, times, 9)
    np.testing.assert_allclose(a, b, rtol=1e-12)


def test_feller_flag() -> None:
    assert Heston(**PARAMS).feller_satisfied
    assert not Heston(**{**PARAMS, "xi": 1.0}).feller_satisfied


@pytest.mark.slow
def test_heston_mc_vs_cf_high_precision_feller_violated() -> None:
    # xi^2 = 0.64 > 2 kappa theta = 0.16: variance hits zero often; full truncation
    # with a fine grid should still match the CF price within 3 SE.
    model = Heston(100, 0.03, 0.04, 2.0, 0.04, 0.8, -0.7, steps_per_year=400, backend="numba")
    paths = model.simulate(400_000, np.array([0.0, 1.0]), 53)
    df = model.discount(1.0)
    for k in (90.0, 100.0, 110.0):
        mean, se, _, _ = summarise(df * np.maximum(paths[:, -1] - k, 0.0), False)
        assert within_se(mean, heston_call(100, k, 1.0, 0.03, 0.04, 2.0, 0.04, 0.8, -0.7), se)


def test_geometric_cv_requires_gbm() -> None:
    heston = Heston(100, 0.05, 0.04, 1.0, 0.04, 0.3, -0.5, steps_per_year=12)
    engine = MonteCarloEngine(1_000, 0, control_variate=GeometricAsianCV(100, MONTHLY))
    with pytest.raises(UnsupportedError):
        engine.price(heston, ArithmeticAsianCall(100, MONTHLY))


def test_likelihood_ratio_unsupported_for_heston() -> None:
    heston = Heston(100, 0.05, 0.04, 1.0, 0.04, 0.3, -0.5, steps_per_year=12)
    with pytest.raises(UnsupportedError):
        likelihood_ratio(heston, EuropeanCall(100, 1.0), "spot", 1_000, 0)


def test_bump_works_for_heston_parameters() -> None:
    heston = Heston(100, 0.05, 0.04, 1.5, 0.04, 0.3, -0.6, steps_per_year=50)
    d = bump_and_revalue(heston, EuropeanCall(100, 1.0), "spot", 1.0, 20_000, 40)
    assert 0.4 < d.value < 0.8 and d.stderr < 0.01
