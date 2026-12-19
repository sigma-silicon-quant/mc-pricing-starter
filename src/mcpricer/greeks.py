"""Monte Carlo Greeks three ways.

**Bump-and-revalue** (finite differences). Central difference with bump :math:`h`:

.. math::
    \\hat\\Delta_h = \\frac{\\hat V(\\theta + h) - \\hat V(\\theta - h)}{2h},
    \\qquad \\text{bias} = O(h^2).

With *common random numbers* (CRN: the same normals for both revaluations) the
two estimates are strongly positively correlated, so
:math:`\\mathrm{Var}(\\hat V_+ - \\hat V_-)` is :math:`O(h^2)` for smooth payoffs and
:math:`\\mathrm{Var}(\\hat\\Delta_h) = O(1)`. Without CRN it is
:math:`O(1/h^2)`. For discontinuous payoffs (digitals) the CRN variance is
:math:`O(1/h)`: too small a bump is noisy, too large is biased.

**Pathwise.** Differentiate inside the expectation:

.. math::
    \\frac{\\partial}{\\partial\\theta}E[f(S)] = E\\Big[\\sum_k
    \\frac{\\partial f}{\\partial S_{t_k}}\\frac{\\partial S_{t_k}}{\\partial \\theta}\\Big].

Unbiased when :math:`f` is Lipschitz (calls, puts, Asians). Fails for
digitals: :math:`\\partial f/\\partial S = 0` a.s., so the estimator is 0.

**Likelihood ratio.** Differentiate the density instead of the payoff:

.. math::
    \\frac{\\partial}{\\partial\\theta}E[f(S)] = E\\big[f(S)\\,
    \\partial_\\theta \\ln p(S;\\theta)\\big].

Needs no smoothness of :math:`f` (works for digitals), but its variance is
larger and grows as the first time step shrinks.

References:
    - Glasserman (2004), Chapter 7.
    - M. Broadie and P. Glasserman, "Estimating security price derivatives
      using simulation", Management Science 42 (1996).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from mcpricer.models.base import Model
from mcpricer.models.gbm import GBM
from mcpricer.payoffs.base import Payoff
from mcpricer.rng import FloatArray, SeedLike

GreekParam = Literal["spot", "vol"]


@dataclass(frozen=True)
class GreekEstimate:
    """A Monte Carlo sensitivity estimate."""

    value: float
    stderr: float
    method: str
    n_paths: int


def _model_param_name(model: Model, param: str) -> str:
    raise NotImplementedError("Milestone M4: check the model has this attribute")


def _discounted(model: Model, payoff: Payoff, z: FloatArray, times: FloatArray) -> FloatArray:
    raise NotImplementedError("Milestone M4: paths from fixed normals -> discounted payoff")


def bump_and_revalue(
    model: Model,
    payoff: Payoff,
    param: str,
    bump: float,
    n_paths: int,
    seed: SeedLike,
    *,
    crn: bool = True,
    second_order: bool = False,
    antithetic: bool = False,
) -> GreekEstimate:
    """Central finite-difference Greek with optional common random numbers.

    Args:
        model: base model (frozen dataclass; bumped copies via ``replace``).
        payoff: any payoff.
        param: model attribute to bump, e.g. ``"spot"``, ``"vol"``, ``"v0"``.
        bump: absolute bump size :math:`h`.
        n_paths: paths per revaluation.
        seed: seed; with ``crn=True`` every revaluation reuses the same normals.
        crn: use common random numbers (default ``True``).
        second_order: return :math:`(V_+ - 2V_0 + V_-)/h^2` (e.g. gamma)
            instead of the first derivative.
        antithetic: antithetic draws (pairs are averaged for the SE).

    Returns:
        :class:`GreekEstimate` whose standard error is computed from per-path
        finite differences (valid under CRN) or from the two independent runs.
    """
    raise NotImplementedError(
        "Milestone M4: central difference; CRN = same normals for up and down"
    )


def _require_gbm(model: Model) -> GBM:
    raise NotImplementedError("Milestone M4: raise UnsupportedError unless GBM")


def pathwise(
    model: Model, payoff: Payoff, param: GreekParam, n_paths: int, seed: SeedLike
) -> GreekEstimate:
    """Pathwise delta (``param="spot"``) or vega (``param="vol"``) under GBM.

    The discount factor does not depend on :math:`S_0` or :math:`\\sigma`, so

    .. math::
        \\hat\\theta_{PW} = e^{-rT}\\frac1N\\sum_i \\sum_k
        \\frac{\\partial f}{\\partial S_{t_k}}(S^{(i)})\\,
        \\frac{\\partial S^{(i)}_{t_k}}{\\partial\\theta}.
    """
    raise NotImplementedError(
        "Milestone M4: discount * payoff.pathwise(paths, times, model.path_sensitivity(...))"
    )


def likelihood_ratio(
    model: Model, payoff: Payoff, param: GreekParam, n_paths: int, seed: SeedLike
) -> GreekEstimate:
    """Likelihood-ratio delta or vega under GBM.

    Estimator: :math:`e^{-rT}\\,\\overline{f(S)\\,\\text{score}}` with the score from
    :meth:`mcpricer.models.gbm.GBM.lr_score`.
    """
    raise NotImplementedError("Milestone M4: discount * payoff * model.lr_score(...)")
