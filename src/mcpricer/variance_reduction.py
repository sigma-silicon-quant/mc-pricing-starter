"""Control variates (antithetic variates live in :mod:`mcpricer.rng`).

Given the target :math:`Y` and a control :math:`X` with known mean
:math:`\\mu_X`, the estimator

.. math::
    \\hat V_{CV} = \\frac1N \\sum_i \\big[Y_i - \\beta (X_i - \\mu_X)\\big]

is unbiased for any fixed :math:`\\beta`, and its variance

.. math::
    \\mathrm{Var}(Y) - 2\\beta\\,\\mathrm{Cov}(X, Y) + \\beta^2\\mathrm{Var}(X)

is minimised by :math:`\\beta^* = \\mathrm{Cov}(X,Y)/\\mathrm{Var}(X)`, giving a
variance-reduction factor of :math:`1/(1-\\rho_{XY}^2)`.

:math:`\\beta^*` is estimated on an *independent* pilot run. Estimating it on
the same paths used for pricing introduces an :math:`O(1/N)` bias; using a
pilot keeps the main estimator exactly unbiased.

References:
    - Glasserman (2004), Section 4.1.
    - A. Kemna and A. Vorst, "A pricing method for options based on average
      asset values", J. Banking & Finance 14 (1990) - geometric Asian control.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from mcpricer.models.base import Model
from mcpricer.rng import FloatArray


def estimate_beta(y: FloatArray, x: FloatArray) -> float:
    """Optimal control coefficient.

    :math:`\\hat\\beta = \\widehat{\\mathrm{Cov}}(X,Y)\\,/\\,\\widehat{\\mathrm{Var}}(X)`.
    """
    raise NotImplementedError("Milestone M3: Cov(X, Y) / Var(X)")


class ControlVariate(ABC):
    """A per-path quantity with a known expectation under the model."""

    @abstractmethod
    def samples(self, model: Model, paths: FloatArray, times: FloatArray) -> FloatArray:
        """Control value per path, discounted to time 0."""

    @abstractmethod
    def expectation(self, model: Model) -> float:
        """Known :math:`E[X]` under the model."""


@dataclass(frozen=True)
class TerminalPriceCV(ControlVariate):
    """Discounted terminal asset price :math:`X = e^{-rT} S_T`, :math:`E[X] = S_0 e^{-qT}`.

    Model-free (holds for any arbitrage-free model with yield :math:`q`), so it
    works for GBM and Heston. Effective for in-the-money vanillas, where the
    payoff is close to linear in :math:`S_T`.
    """

    maturity: float

    def samples(self, model: Model, paths: FloatArray, times: FloatArray) -> FloatArray:
        raise NotImplementedError("Milestone M3: discounted S_T")

    def expectation(self, model: Model) -> float:
        raise NotImplementedError("Milestone M3: S0 e^{-qT}")


@dataclass(frozen=True)
class GeometricAsianCV(ControlVariate):
    """Discounted geometric-Asian call payoff, with the closed form as its mean.

    For an arithmetic-Asian target the correlation between the arithmetic and
    geometric averages is typically above 0.99, so the variance-reduction
    factor :math:`1/(1-\\rho^2)` is very large. Only valid under GBM, where the
    geometric average is log-normal.
    """

    strike: float
    monitoring_times: tuple[float, ...]

    def samples(self, model: Model, paths: FloatArray, times: FloatArray) -> FloatArray:
        raise NotImplementedError(
            "Milestone M3: discounted geometric Asian payoff on the same paths"
        )

    def expectation(self, model: Model) -> float:
        raise NotImplementedError("Milestone M3: closed form; raise UnsupportedError if not GBM")
