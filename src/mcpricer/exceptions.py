"""Exceptions raised by :mod:`mcpricer`."""

from __future__ import annotations


class McPricerError(Exception):
    """Base class for every error raised by this package."""


class ValidationError(McPricerError, ValueError):
    """An input failed validation (bad parameter, malformed time grid, ...)."""


class UnsupportedError(McPricerError, NotImplementedError):
    """A model/payoff/method combination that is mathematically not supported.

    Example: a pathwise delta for a payoff that is discontinuous in the path,
    or a geometric-Asian control variate under a non-GBM model.
    """
