"""Geometric Brownian motion with exact log-step simulation.

Under the risk-neutral measure

.. math::
    dS_t = (r - q) S_t\\,dt + \\sigma S_t\\,dW_t,

whose solution over a step :math:`\\Delta t_k = t_k - t_{k-1}` is

.. math::
    S_{t_k} = S_{t_{k-1}} \\exp\\!\\left((r - q - \\tfrac12\\sigma^2)\\Delta t_k
              + \\sigma\\sqrt{\\Delta t_k}\\,Z_k\\right),\\qquad Z_k \\sim N(0,1).

Simulating :math:`\\log S` this way is exact: there is no discretisation bias
for any step size, so the time grid only needs the dates the payoff looks at.

References:
    - Glasserman (2004), Section 3.2.1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from mcpricer.exceptions import ValidationError
from mcpricer.models.base import Backend, Model
from mcpricer.rng import FloatArray


@dataclass(frozen=True)
class GBM(Model):
    """Black-Scholes geometric Brownian motion.

    Args:
        spot: initial price :math:`S_0 > 0`.
        rate: continuously compounded risk-free rate :math:`r`.
        vol: volatility :math:`\\sigma > 0`.
        dividend: continuous dividend (or repo/foreign) yield :math:`q`.
        backend: ``"numpy"`` (vectorised, default) or ``"numba"`` (compiled
            kernel from :mod:`mcpricer.kernels`). Both give identical paths
            for identical normals.
    """

    spot: float
    rate: float
    vol: float
    dividend: float = 0.0
    backend: Backend = "numpy"

    def __post_init__(self) -> None:
        if self.spot <= 0.0:
            raise ValidationError("spot must be positive")
        if self.vol <= 0.0:
            raise ValidationError("vol must be positive")

    @property
    def n_factors(self) -> int:
        return 1

    def log_increments(self, z: FloatArray, times: FloatArray) -> FloatArray:
        """Exact log-price increments for normals ``z`` of shape ``(n, steps)``."""
        raise NotImplementedError("Milestone M1: (r - q - vol^2/2) dt + vol sqrt(dt) Z")

    def simulate_from_normals(self, z: FloatArray, times: FloatArray) -> FloatArray:
        """Map normals of shape ``(n, steps, 1)`` (or ``(n, steps)``) to paths."""
        raise NotImplementedError(
            "Milestone M1: cumsum of log increments from log S0, then exp; M5: numba backend"
        )

    # ----- sensitivities used by mcpricer.greeks --------------------------------

    def brownian_paths(self, paths: FloatArray, times: FloatArray) -> FloatArray:
        """Recover :math:`W_t = (\\ln(S_t/S_0) - (r - q - \\tfrac12\\sigma^2)t)/\\sigma`."""
        raise NotImplementedError("Milestone M4: invert the exact solution for W_t")

    def path_sensitivity(
        self, paths: FloatArray, times: FloatArray, param: Literal["spot", "vol"]
    ) -> FloatArray:
        """:math:`\\partial S_t/\\partial\\theta` along each path, for the pathwise method.

        .. math::
            \\frac{\\partial S_t}{\\partial S_0} = \\frac{S_t}{S_0},\\qquad
            \\frac{\\partial S_t}{\\partial \\sigma} = S_t\\,(W_t - \\sigma t).
        """
        raise NotImplementedError("Milestone M4: dS/dS0 = S/S0, dS/dvol = S (W_t - vol t)")

    def lr_score(
        self, paths: FloatArray, times: FloatArray, param: Literal["spot", "vol"]
    ) -> FloatArray:
        """Score :math:`\\partial \\ln p(S_{t_1},\\dots,S_{t_n};\\theta)/\\partial\\theta` per path.

        With :math:`Z_k` the standardised log-increments,

        .. math::
            \\text{spot: } \\frac{Z_1}{S_0\\sigma\\sqrt{\\Delta t_1}},\\qquad
            \\text{vol: } \\sum_k\\Big[\\frac{Z_k^2 - 1}{\\sigma} - Z_k\\sqrt{\\Delta t_k}\\Big].

        Only the first increment depends on :math:`S_0`, which is why the
        delta score uses :math:`Z_1` alone.
        """
        raise NotImplementedError("Milestone M4: score of the log-density of the log-increments")
