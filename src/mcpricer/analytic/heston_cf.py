"""Semi-analytic Heston European prices via the characteristic function.

The characteristic function of :math:`\\ln S_T` in the "little Heston trap"
form of Albrecher et al. (2007), which avoids the branch-cut discontinuity of
Heston's original formula for long maturities:

.. math::
    d = \\sqrt{(\\rho\\xi iu - \\kappa)^2 + \\xi^2(iu + u^2)},\\qquad
    g = \\frac{\\kappa - \\rho\\xi iu - d}{\\kappa - \\rho\\xi iu + d},

.. math::
    C = (r-q)iuT + \\frac{\\kappa\\theta}{\\xi^2}\\Big[(\\kappa - \\rho\\xi iu - d)T
        - 2\\ln\\frac{1 - g e^{-dT}}{1 - g}\\Big],\\quad
    D = \\frac{\\kappa - \\rho\\xi iu - d}{\\xi^2}\\,\\frac{1 - e^{-dT}}{1 - g e^{-dT}},

.. math::
    \\varphi(u) = \\exp(iu\\ln S_0 + C + D v_0).

The call is :math:`C = S_0e^{-qT}P_1 - Ke^{-rT}P_2` with

.. math::
    P_2 = \\tfrac12 + \\tfrac1\\pi\\int_0^\\infty
          \\mathrm{Re}\\Big[\\frac{e^{-iu\\ln K}\\varphi(u)}{iu}\\Big]du,\\qquad
    P_1 = \\tfrac12 + \\tfrac1\\pi\\int_0^\\infty
          \\mathrm{Re}\\Big[\\frac{e^{-iu\\ln K}\\varphi(u - i)}{iu\\,\\varphi(-i)}\\Big]du.

Used **only** to validate the Monte Carlo Heston implementation.

References:
    - Heston (1993).
    - H. Albrecher, P. Mayer, W. Schoutens and J. Tistaert, "The little
      Heston trap", Wilmott Magazine (2007).
    - J. Gatheral, *The Volatility Surface* (2006), Ch. 2.
"""

from __future__ import annotations


def heston_char_func(
    u: complex,
    spot: float,
    maturity: float,
    rate: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    dividend: float = 0.0,
) -> complex:
    """:math:`E[e^{iu\\ln S_T}]` under Heston (little-trap form)."""
    raise NotImplementedError("Milestone M5: little-trap characteristic function")


def heston_call(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    dividend: float = 0.0,
    upper: float = 200.0,
) -> float:
    """Heston European call by numerical integration (``scipy.integrate.quad``)."""
    raise NotImplementedError("Milestone M5: P1/P2 Fourier integrals with scipy.integrate.quad")


def heston_put(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    dividend: float = 0.0,
) -> float:
    """Heston European put by put-call parity."""
    raise NotImplementedError("Milestone M5: put-call parity on heston_call")
