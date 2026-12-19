"""Discretely monitored Asian calls.

For monitoring dates :math:`t_1 < \\dots < t_n` (with :math:`t_n = T`):

.. math::
    A = \\frac1n \\sum_{k=1}^n S_{t_k}, \\qquad
    G = \\Big(\\prod_{k=1}^n S_{t_k}\\Big)^{1/n}
      = \\exp\\Big(\\frac1n\\sum_k \\ln S_{t_k}\\Big),

with payoffs :math:`(A - K)^+` and :math:`(G - K)^+`. :math:`G \\le A` by the
AM-GM inequality, so the geometric call is a lower bound for the arithmetic one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mcpricer.exceptions import ValidationError
from mcpricer.models.base import validate_times
from mcpricer.payoffs.base import Payoff
from mcpricer.rng import FloatArray


@dataclass(frozen=True)
class _Asian(Payoff):
    strike: float
    monitoring_times: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.strike <= 0.0:
            raise ValidationError("strike must be positive")
        t = np.asarray(self.monitoring_times, dtype=np.float64)
        if t.size < 1 or t[0] <= 0.0 or np.any(np.diff(t) <= 0.0):
            raise ValidationError("monitoring times must be positive and strictly increasing")
        object.__setattr__(self, "monitoring_times", tuple(float(x) for x in t))

    @property
    def maturity(self) -> float:
        return self.monitoring_times[-1]

    @property
    def is_path_dependent(self) -> bool:
        return True

    def time_grid(self) -> FloatArray:
        return validate_times([0.0, *self.monitoring_times])

    def observed(self, paths: FloatArray, times: FloatArray) -> FloatArray:
        """Path values at the monitoring dates, shape ``(n, n_monitor)``."""
        raise NotImplementedError("Milestone M2: path values at the monitoring dates")


@dataclass(frozen=True)
class ArithmeticAsianCall(_Asian):
    """:math:`(A - K)^+` with :math:`A` the arithmetic average."""

    def __call__(self, paths: FloatArray, times: FloatArray) -> FloatArray:
        raise NotImplementedError("Milestone M2: max(mean - K, 0)")

    def pathwise(self, paths: FloatArray, times: FloatArray, dpaths: FloatArray) -> FloatArray:
        """:math:`\\mathbf 1\\{A > K\\}\\,\\frac1n\\sum_k dS_{t_k}`."""
        raise NotImplementedError("Milestone M4: chain rule through the average")


@dataclass(frozen=True)
class GeometricAsianCall(_Asian):
    """:math:`(G - K)^+` with :math:`G` the geometric average."""

    def geometric_average(self, paths: FloatArray, times: FloatArray) -> FloatArray:
        raise NotImplementedError("Milestone M2: exp of the mean log price")

    def __call__(self, paths: FloatArray, times: FloatArray) -> FloatArray:
        raise NotImplementedError("Milestone M2: max(G - K, 0)")

    def pathwise(self, paths: FloatArray, times: FloatArray, dpaths: FloatArray) -> FloatArray:
        """:math:`\\mathbf 1\\{G > K\\}\\, G\\,\\frac1n\\sum_k dS_{t_k}/S_{t_k}`."""
        raise NotImplementedError("Milestone M4: chain rule through G")
