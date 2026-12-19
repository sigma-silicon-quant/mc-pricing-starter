"""Continuously monitored up-and-out call and the BGK discrete-monitoring correction.

For :math:`S_0 < H` and :math:`K < H` (Reiner-Rubinstein, in Hull's notation):

.. math::
    \\lambda = \\frac{r - q + \\sigma^2/2}{\\sigma^2},\\quad
    x_1 = \\frac{\\ln(S_0/H)}{\\sigma\\sqrt T} + \\lambda\\sigma\\sqrt T,\\quad
    y_1 = \\frac{\\ln(H/S_0)}{\\sigma\\sqrt T} + \\lambda\\sigma\\sqrt T,\\quad
    y = \\frac{\\ln(H^2/(S_0K))}{\\sigma\\sqrt T} + \\lambda\\sigma\\sqrt T,

.. math::
    c_{ui} = S_0e^{-qT}N(x_1) - Ke^{-rT}N(x_1 - \\sigma\\sqrt T)
      - S_0e^{-qT}(H/S_0)^{2\\lambda}[N(-y) - N(-y_1)]
      + Ke^{-rT}(H/S_0)^{2\\lambda-2}[N(-y+\\sigma\\sqrt T) - N(-y_1+\\sigma\\sqrt T)],

and :math:`c_{uo} = c - c_{ui}`. If :math:`K \\ge H` the up-and-out call is
worthless (it can only pay when :math:`S_T > K \\ge H`, by which point it is out).

Broadie-Glasserman-Kou continuity correction for :math:`m` equally spaced
monitoring dates, :math:`\\Delta t = T/m`:

.. math::
    V_{\\text{discrete}}(H) \\approx
    V_{\\text{continuous}}\\big(H e^{+\\beta\\sigma\\sqrt{\\Delta t}}\\big),
    \\qquad \\beta = -\\frac{\\zeta(1/2)}{\\sqrt{2\\pi}} \\approx 0.5826.

References:
    - M. Rubinstein and E. Reiner, "Breaking down the barriers", Risk (1991).
    - Hull, *Options, Futures, and Other Derivatives*, Section 26.9.
    - M. Broadie, P. Glasserman and S. Kou, "A continuity correction for discrete
      barrier options", Mathematical Finance 7 (1997).
"""

from __future__ import annotations

import math

from scipy.special import zeta

#: :math:`\\beta = -\\zeta(1/2)/\\sqrt{2\\pi}`
BGK_BETA: float = float(-zeta(0.5) / math.sqrt(2.0 * math.pi))


def up_and_out_call_continuous(
    spot: float,
    strike: float,
    barrier: float,
    maturity: float,
    rate: float,
    vol: float,
    dividend: float = 0.0,
) -> float:
    """Continuously monitored up-and-out call (zero rebate)."""
    raise NotImplementedError("Milestone M3: Reiner-Rubinstein, c_uo = c - c_ui")


def bgk_shifted_barrier(barrier: float, vol: float, maturity: float, n_monitor: int) -> float:
    """Shifted barrier :math:`H e^{\\beta\\sigma\\sqrt{T/m}}` for an *up* barrier."""
    raise NotImplementedError("Milestone M3: H exp(beta vol sqrt(T/m))")


def up_and_out_call_discrete_bgk(
    spot: float,
    strike: float,
    barrier: float,
    maturity: float,
    rate: float,
    vol: float,
    n_monitor: int,
    dividend: float = 0.0,
) -> float:
    """BGK approximation of the discretely monitored up-and-out call."""
    raise NotImplementedError("Milestone M3: continuous formula at the shifted barrier")
