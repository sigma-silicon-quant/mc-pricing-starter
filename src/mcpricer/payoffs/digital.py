"""Cash-or-nothing digital call.

.. math::
    f(S_T) = C\\,\\mathbf 1\\{S_T > K\\}.

The payoff is a step function of :math:`S_T`: its derivative is zero almost
everywhere and a Dirac mass at :math:`K`. The pathwise estimator
:math:`E[f'(S_T)\\,\\partial S_T/\\partial\\theta]` therefore returns 0 for
delta and vega, which is wrong: the Dirac mass carries all of the true
sensitivity. Use likelihood-ratio or bump-and-revalue Greeks instead.
"""

from __future__ import annotations

from dataclasses import dataclass

from mcpricer.exceptions import ValidationError
from mcpricer.payoffs.base import Payoff
from mcpricer.rng import FloatArray


@dataclass(frozen=True)
class CashOrNothingCall(Payoff):
    """Pays ``cash`` at ``expiry`` if :math:`S_T > K`."""

    strike: float
    expiry: float
    cash: float = 1.0

    def __post_init__(self) -> None:
        if self.strike <= 0.0 or self.expiry <= 0.0:
            raise ValidationError("strike and expiry must be positive")

    @property
    def maturity(self) -> float:
        return self.expiry

    @property
    def is_path_dependent(self) -> bool:
        return False

    def __call__(self, paths: FloatArray, times: FloatArray) -> FloatArray:
        raise NotImplementedError("Milestone M2: cash * 1{S_T > K}")

    def pathwise(self, paths: FloatArray, times: FloatArray, dpaths: FloatArray) -> FloatArray:
        """Returns zeros: the a.s. derivative of an indicator. Deliberately wrong.

        Kept (rather than raising) so the M4 report can *show* that the naive
        pathwise estimator for a digital is identically zero. See the module
        docstring.
        """
        raise NotImplementedError("Milestone M4: what is d/dS of an indicator almost everywhere?")
