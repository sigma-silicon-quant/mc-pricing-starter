"""Closed form for the discretely monitored geometric-Asian call under GBM.

With monitoring dates :math:`t_1,\\dots,t_n` and :math:`T = t_n`,

.. math::
    \\ln G = \\ln S_0 + \\frac1n\\sum_k\\Big[(r - q - \\tfrac12\\sigma^2)t_k
             + \\sigma W_{t_k}\\Big]

is Gaussian with

.. math::
    \\mu_G = \\ln S_0 + (r - q - \\tfrac12\\sigma^2)\\,\\bar t,\\qquad
    \\sigma_G^2 = \\frac{\\sigma^2}{n^2}\\sum_{j,k}\\min(t_j, t_k),

so

.. math::
    C_G = e^{-rT}\\Big[e^{\\mu_G + \\frac12\\sigma_G^2} N(d_1) - K N(d_2)\\Big],\\quad
    d_1 = \\frac{\\mu_G - \\ln K + \\sigma_G^2}{\\sigma_G},\\quad d_2 = d_1 - \\sigma_G.

References:
    - A. Kemna and A. Vorst (1990).
    - Glasserman (2004), Section 4.1.2, Example 4.1.2.
"""

from __future__ import annotations

from mcpricer.rng import FloatArray


def geometric_asian_moments(
    spot: float,
    monitoring_times: FloatArray,
    rate: float,
    vol: float,
    dividend: float = 0.0,
) -> tuple[float, float]:
    """Return :math:`(\\mu_G, \\sigma_G^2)`, the mean and variance of :math:`\\ln G`."""
    raise NotImplementedError("Milestone M2: mean and variance of log G, see the module docstring")


def geometric_asian_call(
    spot: float,
    strike: float,
    monitoring_times: FloatArray,
    rate: float,
    vol: float,
    dividend: float = 0.0,
) -> float:
    """Price of the discretely monitored geometric-Asian call."""
    raise NotImplementedError("Milestone M2: Black-style formula on the log-normal G")
