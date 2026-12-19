"""European call and put.

.. math::
    \\text{call: } (S_T - K)^+, \\qquad \\text{put: } (K - S_T)^+.
"""

from __future__ import annotations

from dataclasses import dataclass

from mcpricer.exceptions import ValidationError
from mcpricer.payoffs.base import Payoff
from mcpricer.rng import FloatArray


@dataclass(frozen=True)
class _European(Payoff):
    strike: float
    expiry: float

    def __post_init__(self) -> None:
        if self.strike <= 0.0 or self.expiry <= 0.0:
            raise ValidationError("strike and expiry must be positive")

    @property
    def maturity(self) -> float:
        return self.expiry

    @property
    def is_path_dependent(self) -> bool:
        return False

    def terminal(self, paths: FloatArray, times: FloatArray) -> FloatArray:
        raise NotImplementedError("Milestone M1: the column of paths at expiry (use column_index)")


@dataclass(frozen=True)
class EuropeanCall(_European):
    """European call :math:`(S_T - K)^+`."""

    def __call__(self, paths: FloatArray, times: FloatArray) -> FloatArray:
        raise NotImplementedError("Milestone M1: max(S_T - K, 0)")

    def pathwise(self, paths: FloatArray, times: FloatArray, dpaths: FloatArray) -> FloatArray:
        """:math:`\\mathbf 1\\{S_T > K\\}\\, dS_T`."""
        raise NotImplementedError("Milestone M4: indicator times dS_T")


@dataclass(frozen=True)
class EuropeanPut(_European):
    """European put :math:`(K - S_T)^+`."""

    def __call__(self, paths: FloatArray, times: FloatArray) -> FloatArray:
        raise NotImplementedError("Milestone M1: max(K - S_T, 0)")

    def pathwise(self, paths: FloatArray, times: FloatArray, dpaths: FloatArray) -> FloatArray:
        """:math:`-\\mathbf 1\\{S_T < K\\}\\, dS_T`."""
        raise NotImplementedError("Milestone M4: minus indicator times dS_T")
