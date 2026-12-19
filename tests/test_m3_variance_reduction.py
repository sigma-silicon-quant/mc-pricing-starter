"""M3: antithetic variates, control variates, Sobol/Brownian bridge, BGK barrier correction."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mcpricer.analytic.barrier import (
    BGK_BETA,
    up_and_out_call_continuous,
    up_and_out_call_discrete_bgk,
)
from mcpricer.analytic.black_scholes import bs_price
from mcpricer.engine import MonteCarloEngine
from mcpricer.exceptions import ValidationError
from mcpricer.models.gbm import GBM
from mcpricer.payoffs import ArithmeticAsianCall, EuropeanCall, UpAndOutCall
from mcpricer.rng import brownian_bridge_increments, sobol_normals, standard_normals
from mcpricer.variance_reduction import GeometricAsianCV, TerminalPriceCV, estimate_beta
from tests.conftest import within_se

pytestmark = pytest.mark.m3

MODEL = GBM(100.0, 0.05, 0.2, 0.0)
MONTHLY = tuple(float(x) for x in np.linspace(0, 1, 13)[1:])
N = 100_000


def test_antithetic_layout_pairs_rows() -> None:
    z = standard_normals(np.random.default_rng(0), (6, 3), antithetic=True)
    np.testing.assert_array_equal(z[:3], -z[3:])
    with pytest.raises(ValidationError):
        standard_normals(np.random.default_rng(0), (5, 3), antithetic=True)


def test_antithetic_reduces_variance_and_stays_unbiased() -> None:
    call = EuropeanCall(100, 1.0)
    plain = MonteCarloEngine(N, 21).price(MODEL, call)
    anti = MonteCarloEngine(N, 21, antithetic=True).price(MODEL, call)
    assert anti.variance_per_path < plain.variance_per_path
    assert within_se(anti.price, bs_price("call", 100, 100, 1, 0.05, 0.2), anti.stderr)


def test_estimate_beta_recovers_linear_coefficient() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal(100_000)
    y = 2.5 * x + 0.1 * rng.standard_normal(100_000)
    assert estimate_beta(y, x) == pytest.approx(2.5, abs=0.01)


def test_terminal_price_cv_reduces_variance_itm_call() -> None:
    call = EuropeanCall(80, 1.0)
    plain = MonteCarloEngine(N, 22).price(MODEL, call)
    cv = MonteCarloEngine(N, 22, control_variate=TerminalPriceCV(1.0)).price(MODEL, call)
    assert plain.variance_per_path / cv.variance_per_path > 5.0
    assert within_se(cv.price, bs_price("call", 100, 80, 1, 0.05, 0.2), cv.stderr)


def test_geometric_cv_for_arithmetic_asian_large_factor_and_unbiased() -> None:
    payoff = ArithmeticAsianCall(100, MONTHLY)
    plain = MonteCarloEngine(N, 23).price(MODEL, payoff)
    cv = MonteCarloEngine(N, 24, control_variate=GeometricAsianCV(100, MONTHLY)).price(
        MODEL, payoff
    )
    assert plain.variance_per_path / cv.variance_per_path > 10.0
    # different seeds: independent estimates of the same number
    assert within_se(cv.price, plain.price, math.hypot(cv.stderr, plain.stderr))
    assert cv.beta is not None and 0.8 < cv.beta < 1.2


def test_sobol_normals_shape_and_moments() -> None:
    z = sobol_normals(4096, 8, seed=0)
    assert z.shape == (4096, 8)
    assert np.all(np.abs(z.mean(axis=0)) < 0.01)
    assert np.all(np.abs(z.std(axis=0) - 1.0) < 0.02)


def test_brownian_bridge_terminal_and_covariance() -> None:
    times = np.linspace(0.0, 1.0, 9)
    z = np.random.default_rng(3).standard_normal((200_000, 8))
    inc = brownian_bridge_increments(z, times)
    w = np.cumsum(inc * np.sqrt(np.diff(times)), axis=1)
    # first coordinate drives W_T exactly
    np.testing.assert_allclose(w[:, -1], z[:, 0], atol=1e-12)
    # Cov(W_s, W_t) = min(s, t)
    cov = np.cov(w, rowvar=False)
    target = np.minimum.outer(times[1:], times[1:])
    assert np.max(np.abs(cov - target)) < 0.01


def test_bgk_beta_constant() -> None:
    assert BGK_BETA == pytest.approx(0.5826, abs=1e-4)


def test_continuous_barrier_limits() -> None:
    args = (100.0, 100.0)
    call = bs_price("call", 100, 100, 1, 0.05, 0.2)
    assert up_and_out_call_continuous(*args, 1e4, 1.0, 0.05, 0.2) == pytest.approx(call, rel=1e-9)
    assert up_and_out_call_continuous(*args, 95.0, 1.0, 0.05, 0.2) == 0.0
    vals = [up_and_out_call_continuous(*args, h, 1.0, 0.05, 0.2) for h in (110, 120, 140, 200)]
    assert all(a < b for a, b in zip(vals, vals[1:], strict=False))


@pytest.mark.parametrize("n_monitor", [12, 52])
def test_bgk_shift_reduces_discrete_monitoring_bias(n_monitor: int) -> None:
    s, k, h, t, r, v = 100.0, 100.0, 125.0, 1.0, 0.05, 0.2
    res = MonteCarloEngine(N, 25).price(MODEL, UpAndOutCall.uniform(k, h, t, n_monitor))
    cont = up_and_out_call_continuous(s, k, h, t, r, v)
    bgk = up_and_out_call_discrete_bgk(s, k, h, t, r, v, n_monitor)
    assert res.price > cont + 3 * res.stderr  # discrete monitoring knocks out less often
    assert abs(res.price - bgk) < abs(res.price - cont)


def test_randomized_qmc_with_bridge_beats_pseudo_random_for_asian() -> None:
    from mcpricer.engine import randomized_qmc_price

    payoff = ArithmeticAsianCall(100, MONTHLY)
    n = 2**16
    pseudo = MonteCarloEngine(n, 26).price(MODEL, payoff)
    qmc_bb = randomized_qmc_price(MODEL, payoff, n, 27, n_randomizations=16, bridge=True)
    assert within_se(qmc_bb.price, pseudo.price, math.hypot(pseudo.stderr, qmc_bb.stderr))
    assert qmc_bb.stderr < pseudo.stderr / 3


def test_antithetic_plus_cv_beats_cv_alone_atm_call() -> None:
    # Stacking techniques should not make things worse.
    call = EuropeanCall(100, 1.0)
    cv = MonteCarloEngine(N, 28, control_variate=TerminalPriceCV(1.0)).price(MODEL, call)
    both = MonteCarloEngine(N, 28, antithetic=True, control_variate=TerminalPriceCV(1.0)).price(
        MODEL, call
    )
    assert both.variance_per_path < cv.variance_per_path
