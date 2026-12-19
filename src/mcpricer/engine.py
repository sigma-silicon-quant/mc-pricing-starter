"""Monte Carlo pricing engine.

The engine prices any :class:`~mcpricer.models.base.Model` against any
:class:`~mcpricer.payoffs.base.Payoff` with no special-casing:

1. ask the payoff for its observation grid,
2. ask the model for paths on that grid,
3. discount the payoff and average.

With :math:`Y_i = e^{-rT} f(S^{(i)})` the estimator and its standard error are

.. math::
    \\hat V_N = \\frac1N\\sum_{i=1}^N Y_i,\\qquad
    \\mathrm{SE} = \\frac{s_Y}{\\sqrt N},\\qquad
    \\mathrm{CI}_{95\\%} = \\hat V_N \\pm 1.96\\,\\mathrm{SE}.

Under antithetic sampling the i.i.d. units are the *pairs*
:math:`\\tfrac12(Y_i + Y_{i+N/2})`, and the standard error is computed from
them; treating the :math:`N` correlated values as independent would understate
the error.

With a control variate :math:`X` of known mean :math:`\\mu_X`, each sample is
replaced by :math:`Y_i - \\beta (X_i - \\mu_X)` with :math:`\\beta` estimated on an
independent pilot run (see :mod:`mcpricer.variance_reduction`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mcpricer.exceptions import ValidationError
from mcpricer.models.base import Model
from mcpricer.payoffs.base import Payoff
from mcpricer.rng import FloatArray, SeedLike
from mcpricer.variance_reduction import ControlVariate


@dataclass(frozen=True)
class PricingResult:
    """Monte Carlo estimate with its sampling error.

    Attributes:
        price: point estimate (discounted).
        stderr: standard error of ``price``.
        ci_low, ci_high: two-sided confidence interval (default 95%).
        n_paths: number of simulated paths (antithetic pairs count as 2).
        seconds: wall-clock time of the main run (excludes the pilot).
        beta: control-variate coefficient used, if any.
    """

    price: float
    stderr: float
    ci_low: float
    ci_high: float
    n_paths: int
    seconds: float
    beta: float | None = None

    @property
    def variance_per_path(self) -> float:
        """:math:`N\\cdot\\mathrm{SE}^2`: variance per simulated path.

        The ratio of this quantity between two methods at equal ``n_paths`` is
        the variance-reduction factor.
        """
        return self.stderr**2 * self.n_paths


def summarise(
    samples: FloatArray, antithetic: bool, confidence: float = 0.95
) -> tuple[float, float, float, float]:
    """Mean, standard error and CI of per-path discounted samples.

    Args:
        samples: discounted payoff per path, shape ``(n,)``.
        antithetic: if ``True``, rows ``i`` and ``i + n/2`` are averaged into
            one i.i.d. observation before the variance is computed.
        confidence: two-sided confidence level.

    Returns:
        ``(mean, stderr, ci_low, ci_high)``.
    """
    raise NotImplementedError(
        "Milestone M1: mean, SE = std(ddof=1)/sqrt(n), CI; M3: average antithetic pairs first"
    )


def discounted_payoffs(
    model: Model,
    payoff: Payoff,
    n_paths: int,
    rng: SeedLike,
    antithetic: bool = False,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Simulate and return ``(discounted payoff per path, paths, times)``."""
    raise NotImplementedError("Milestone M1: payoff grid -> model paths -> discounted payoff")


@dataclass(frozen=True)
class MonteCarloEngine:
    """Prices any model x payoff combination.

    Args:
        n_paths: number of paths in the main run.
        seed: integer seed (or generator). Same seed, same answer, bit for bit.
        antithetic: use antithetic variates.
        control_variate: optional control variate; its :math:`\\beta` is
            estimated on an independent pilot run of ``pilot_paths`` paths.
        pilot_paths: size of the pilot run.
        confidence: confidence level for the interval.
    """

    n_paths: int
    seed: SeedLike
    antithetic: bool = False
    control_variate: ControlVariate | None = None
    pilot_paths: int = 10_000
    confidence: float = 0.95

    def __post_init__(self) -> None:
        if self.n_paths < 2:
            raise ValidationError("n_paths must be at least 2")
        if self.antithetic and self.n_paths % 2:
            raise ValidationError("antithetic sampling needs an even n_paths")

    def _streams(self) -> tuple[np.random.Generator, np.random.Generator]:
        raise NotImplementedError(
            "Milestone M1: main stream from the seed; M3: an independent pilot stream"
        )

    def price(self, model: Model, payoff: Payoff) -> PricingResult:
        """Estimate the discounted expected payoff."""
        raise NotImplementedError(
            "Milestone M1: simulate, discount, summarise; M3: control variate with pilot beta"
        )


def randomized_qmc_price(
    model: Model,
    payoff: Payoff,
    n_paths: int,
    seed: SeedLike,
    n_randomizations: int = 16,
    bridge: bool = True,
    confidence: float = 0.95,
) -> PricingResult:
    """Randomised quasi-Monte Carlo price with scrambled Sobol points.

    A single Sobol point set has no sampling variance to estimate, so the
    standard error comes from ``n_randomizations`` independent Owen scramblings,
    each of ``n_paths // n_randomizations`` points (keep that a power of two):

    .. math::
        \\hat V = \\frac1R\\sum_{r=1}^R \\hat V^{(r)},\\qquad
        \\mathrm{SE} = \\frac{s_{\\hat V^{(r)}}}{\\sqrt R}.

    Args:
        model: a one-factor model (e.g. GBM). The Sobol dimension is the number
            of time steps.
        payoff: any payoff.
        n_paths: total number of paths over all randomisations.
        seed: seed for the scramblings.
        n_randomizations: number of independent scramblings :math:`R`.
        bridge: build the Brownian path by Brownian-bridge ordering so that the
            first Sobol coordinates drive the coarse path shape.
        confidence: confidence level for the interval.
    """
    raise NotImplementedError("Milestone M3: R independent scramblings, SE across their means")
