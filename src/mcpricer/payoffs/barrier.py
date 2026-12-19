"""Discretely monitored up-and-out call.

.. math::
    f = (S_T - K)^+\\;\\mathbf 1\\Big\\{\\max_{k} S_{t_k} < H\\Big\\}

with the maximum taken over the monitoring dates only. A path that crosses
:math:`H` *between* two monitoring dates and comes back is not knocked out, so
the discretely monitored price is **above** the continuously monitored one.
Broadie, Glasserman and Kou (1997) show that the discrete price is matched to
:math:`O(1/\\sqrt m)` accuracy by the continuous formula with the shifted barrier
:math:`H e^{\\beta\\sigma\\sqrt{\\Delta t}}`,
:math:`\\beta = -\\zeta(\\tfrac12)/\\sqrt{2\\pi}\\approx 0.5826`
(see :mod:`mcpricer.analytic.barrier`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mcpricer.exceptions import ValidationError
from mcpricer.models.base import validate_times
from mcpricer.payoffs.base import Payoff
from mcpricer.rng import FloatArray


@dataclass(frozen=True)
class UpAndOutCall(Payoff):
    """Up-and-out call, knocked out if any monitored :math:`S_{t_k} \\ge H`.

    Args:
        strike: :math:`K`.
        barrier: :math:`H` (must exceed the spot for the option to be alive).
        monitoring_times: :math:`t_1 < \\dots < t_m = T`. ``t = 0`` is not
            monitored.
        rebate: paid at maturity if knocked out (default 0).
    """

    strike: float
    barrier: float
    monitoring_times: tuple[float, ...]
    rebate: float = 0.0

    def __post_init__(self) -> None:
        if self.strike <= 0.0 or self.barrier <= 0.0:
            raise ValidationError("strike and barrier must be positive")
        t = np.asarray(self.monitoring_times, dtype=np.float64)
        if t.size < 1 or t[0] <= 0.0 or np.any(np.diff(t) <= 0.0):
            raise ValidationError("monitoring times must be positive and strictly increasing")
        object.__setattr__(self, "monitoring_times", tuple(float(x) for x in t))

    @classmethod
    def uniform(
        cls,
        strike: float,
        barrier: float,
        maturity: float,
        n_monitor: int,
        rebate: float = 0.0,
    ) -> UpAndOutCall:
        """Equally spaced monitoring: :math:`t_k = kT/m`, :math:`k = 1..m`."""
        times = tuple(float(x) for x in np.linspace(0.0, maturity, n_monitor + 1)[1:])
        return cls(strike, barrier, times, rebate)

    @property
    def maturity(self) -> float:
        return self.monitoring_times[-1]

    @property
    def is_path_dependent(self) -> bool:
        return True

    def time_grid(self) -> FloatArray:
        return validate_times([0.0, *self.monitoring_times])

    def alive(self, paths: FloatArray, times: FloatArray) -> FloatArray:
        """Boolean (as float) mask of paths that never touched the barrier."""
        raise NotImplementedError("Milestone M2: max over monitored prices below the barrier")

    def __call__(self, paths: FloatArray, times: FloatArray) -> FloatArray:
        raise NotImplementedError("Milestone M2: alive * call payoff + knocked-out * rebate")
