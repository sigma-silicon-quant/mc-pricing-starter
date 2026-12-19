"""Heston stochastic volatility with full-truncation Euler.

.. math::
    dS_t = (r - q) S_t\\,dt + \\sqrt{v_t}\\,S_t\\,dW^S_t,\\qquad
    dv_t = \\kappa(\\theta - v_t)\\,dt + \\xi\\sqrt{v_t}\\,dW^v_t,\\qquad
    d\\langle W^S, W^v\\rangle_t = \\rho\\,dt.

Discretisation (Lord, Koekkoek and van Dijk 2010, "full truncation"), with
:math:`v^+ = \\max(v, 0)` and correlated normals
:math:`Z^v = \\rho Z^S + \\sqrt{1-\\rho^2}\\,Z^\\perp`:

.. math::
    \\ln S_{k+1} = \\ln S_k + (r - q - \\tfrac12 v_k^+)\\Delta t + \\sqrt{v_k^+\\Delta t}\\,Z^S_k,

.. math::
    v_{k+1} = v_k + \\kappa(\\theta - v_k^+)\\Delta t + \\xi\\sqrt{v_k^+\\Delta t}\\,Z^v_k.

The variance process itself is allowed to go negative; only its positive part
enters the drift and diffusion. Among the simple Euler fixes (absorption,
reflection, partial truncation) this one has the smallest bias in the
comparison by Lord et al. Euler is still biased at :math:`O(\\Delta t)`, so the
model sub-steps every requested interval to at most ``1/steps_per_year``.

Log-price stepping keeps :math:`S > 0` and makes the price step exact given
the variance path's left-point value.

References:
    - S. Heston, "A closed-form solution for options with stochastic
      volatility", Review of Financial Studies 6 (1993).
    - R. Lord, R. Koekkoek and D. van Dijk, "A comparison of biased simulation
      schemes for stochastic volatility models", Quantitative Finance 10 (2010).
    - L. Andersen, "Efficient simulation of the Heston stochastic volatility
      model", J. Computational Finance 11 (2008) - QE scheme (not implemented).
"""

from __future__ import annotations

from dataclasses import dataclass

from mcpricer.exceptions import ValidationError
from mcpricer.models.base import Backend, IntArray, Model
from mcpricer.rng import FloatArray


@dataclass(frozen=True)
class Heston(Model):
    """Heston model simulated by full-truncation Euler.

    Args:
        spot: :math:`S_0`.
        rate: :math:`r`.
        v0: initial variance :math:`v_0` (not volatility).
        kappa: mean-reversion speed :math:`\\kappa`.
        theta: long-run variance :math:`\\theta`.
        xi: vol of variance :math:`\\xi`.
        rho: spot-variance correlation :math:`\\rho \\in (-1, 1)`.
        dividend: :math:`q`.
        steps_per_year: minimum number of Euler steps per year of simulated
            time; every requested interval is split into
            :math:`\\lceil \\Delta t \\cdot \\text{steps\\_per\\_year}\\rceil` sub-steps.
        backend: ``"numpy"`` or ``"numba"``.
    """

    spot: float
    rate: float
    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float
    dividend: float = 0.0
    steps_per_year: int = 200
    backend: Backend = "numpy"

    def __post_init__(self) -> None:
        if self.spot <= 0 or self.v0 < 0 or self.kappa <= 0 or self.theta <= 0 or self.xi <= 0:
            raise ValidationError("spot, kappa, theta, xi must be positive and v0 >= 0")
        if not -1.0 < self.rho < 1.0:
            raise ValidationError("rho must lie in (-1, 1)")
        if self.steps_per_year < 1:
            raise ValidationError("steps_per_year must be at least 1")

    @property
    def n_factors(self) -> int:
        return 2

    @property
    def feller_satisfied(self) -> bool:
        """Feller condition :math:`2\\kappa\\theta \\ge \\xi^2`.

        When it holds, the continuous-time variance never reaches zero.
        """
        return 2.0 * self.kappa * self.theta >= self.xi**2

    def simulation_grid(self, times: FloatArray) -> tuple[FloatArray, IntArray]:
        """Insert Euler sub-steps; return the fine grid and indices of ``times`` in it."""
        raise NotImplementedError(
            "Milestone M5: split each interval into ceil(dt * steps_per_year) Euler sub-steps"
        )

    def simulate_from_normals(self, z: FloatArray, times: FloatArray) -> FloatArray:
        """Map normals of shape ``(n, fine_steps, 2)`` to prices on ``times``."""
        raise NotImplementedError(
            "Milestone M5: full-truncation Euler in log S, see the module docstring"
        )
