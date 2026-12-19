"""M1: GBM exact simulation, European payoffs and the engine vs Black-Scholes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mcpricer.analytic.black_scholes import bs_price
from mcpricer.engine import MonteCarloEngine, discounted_payoffs, summarise
from mcpricer.exceptions import ValidationError
from mcpricer.models.gbm import GBM
from mcpricer.payoffs.vanilla import EuropeanCall, EuropeanPut
from tests.conftest import within_se

pytestmark = pytest.mark.m1

# ITM / ATM / OTM, short / long maturity: (spot, strike, T, r, vol, q)
PARAM_SETS = [
    (100.0, 100.0, 1.0, 0.05, 0.20, 0.00),  # ATM, 1y
    (100.0, 80.0, 0.25, 0.03, 0.30, 0.01),  # ITM, short
    (100.0, 130.0, 2.0, 0.01, 0.15, 0.02),  # OTM, long
    (100.0, 95.0, 5.0, 0.04, 0.25, 0.00),  # ITM, long
    (100.0, 110.0, 0.1, 0.02, 0.35, 0.00),  # OTM, very short
]
N = 200_000


@pytest.mark.parametrize("s,k,t,r,v,q", PARAM_SETS)
def test_european_call_and_put_vs_black_scholes(
    s: float, k: float, t: float, r: float, v: float, q: float
) -> None:
    model = GBM(s, r, v, q)
    engine = MonteCarloEngine(N, seed=20240101)
    call = engine.price(model, EuropeanCall(k, t))
    put = engine.price(model, EuropeanPut(k, t))
    assert within_se(call.price, bs_price("call", s, k, t, r, v, q), call.stderr)
    assert within_se(put.price, bs_price("put", s, k, t, r, v, q), put.stderr)
    assert call.ci_low < call.price < call.ci_high


@pytest.mark.parametrize("s,k,t,r,v,q", PARAM_SETS)
def test_put_call_parity_monte_carlo(
    s: float, k: float, t: float, r: float, v: float, q: float
) -> None:
    # C - P per path = e^{-rT}(S_T - K): estimate it on the same paths and
    # compare with the model-free forward value.
    model = GBM(s, r, v, q)
    yc, _, _ = discounted_payoffs(model, EuropeanCall(k, t), N, 7)
    yp, _, _ = discounted_payoffs(model, EuropeanPut(k, t), N, 7)
    mean, se, _, _ = summarise(yc - yp, antithetic=False)
    assert within_se(mean, s * math.exp(-q * t) - k * math.exp(-r * t), se)


def test_same_seed_is_bit_identical() -> None:
    model = GBM(100, 0.05, 0.2)
    a = MonteCarloEngine(10_000, seed=123).price(model, EuropeanCall(100, 1))
    b = MonteCarloEngine(10_000, seed=123).price(model, EuropeanCall(100, 1))
    c = MonteCarloEngine(10_000, seed=124).price(model, EuropeanCall(100, 1))
    assert a.price == b.price and a.stderr == b.stderr
    assert a.price != c.price


def test_gbm_paths_shape_dtype_and_start() -> None:
    model = GBM(100, 0.05, 0.2)
    times = np.array([0.0, 0.25, 0.5, 1.0])
    paths = model.simulate(1_000, times, 1)
    assert paths.shape == (1_000, 4)
    assert paths.dtype == np.float64
    assert np.all(paths[:, 0] == 100.0)
    assert np.all(paths > 0)


def test_gbm_terminal_log_moments() -> None:
    model = GBM(100, 0.05, 0.2, 0.01)
    t = 2.0
    s_t = model.simulate(400_000, [0.0, t], 3)[:, -1]
    log_s = np.log(s_t)
    se_mean = log_s.std(ddof=1) / math.sqrt(log_s.size)
    assert within_se(log_s.mean(), math.log(100) + (0.05 - 0.01 - 0.02) * t, se_mean)
    assert within_se(s_t.mean(), model.forward(t), s_t.std(ddof=1) / math.sqrt(s_t.size))


def test_exact_scheme_is_grid_independent() -> None:
    # Exact log-stepping: the terminal law does not depend on the number of steps.
    model = GBM(100, 0.05, 0.3)
    coarse = MonteCarloEngine(100_000, 5).price(model, EuropeanCall(100, 1.0))
    fine_paths = model.simulate(100_000, np.linspace(0, 1, 51), 6)
    y = model.discount(1.0) * np.maximum(fine_paths[:, -1] - 100, 0)
    mean, se, _, _ = summarise(y, False)
    assert within_se(mean - coarse.price, 0.0, math.hypot(se, coarse.stderr))


@pytest.mark.parametrize("bad", [[0.5, 1.0], [0.0], [0.0, 1.0, 1.0], [0.0, 2.0, 1.0]])
def test_time_grid_validation(bad: list[float]) -> None:
    with pytest.raises(ValidationError):
        GBM(100, 0.05, 0.2).simulate(10, bad, 0)


def test_invalid_model_parameters() -> None:
    with pytest.raises(ValidationError):
        GBM(-1, 0.05, 0.2)
    with pytest.raises(ValidationError):
        GBM(100, 0.05, 0.0)
