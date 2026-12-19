"""Abstract payoff interface.

A payoff maps simulated paths to an *undiscounted* cash flow per path, paid at
``maturity``. It declares the observation dates it needs through
:meth:`Payoff.time_grid`; the engine simulates on exactly that grid, so the
model never needs to know which payoff it is serving.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import numpy.typing as npt

from mcpricer.exceptions import UnsupportedError, ValidationError
from mcpricer.models.base import validate_times
from mcpricer.rng import FloatArray


def column_index(times: FloatArray, query: FloatArray | float) -> npt.NDArray[np.intp]:
    """Indices of the ``query`` times inside the simulation grid ``times``.

    Raises:
        ValidationError: if a query time is not on the grid (to 1e-12).
    """
    q = np.atleast_1d(np.asarray(query, dtype=np.float64))
    idx = np.searchsorted(times, q - 1e-12)
    idx = np.clip(idx, 0, times.size - 1)
    if not np.allclose(times[idx], q, rtol=0.0, atol=1e-12):
        raise ValidationError(f"payoff observation times {q} are not on the simulation grid")
    return idx


class Payoff(ABC):
    """A European-style claim on a path, paid at :attr:`maturity`."""

    @property
    @abstractmethod
    def maturity(self) -> float:
        """Payment / expiry date in years."""

    @property
    @abstractmethod
    def is_path_dependent(self) -> bool:
        """``True`` if the payoff looks at the path before maturity."""

    def time_grid(self) -> FloatArray:
        """Observation grid the payoff needs, starting at 0.

        Path-independent payoffs need only ``[0, T]``; path-dependent payoffs
        return ``[0, t_1, ..., t_n]``.
        """
        return validate_times([0.0, self.maturity])

    @abstractmethod
    def __call__(self, paths: FloatArray, times: FloatArray) -> FloatArray:
        """Undiscounted payoff per path, shape ``(n_paths,)``."""

    def pathwise(self, paths: FloatArray, times: FloatArray, dpaths: FloatArray) -> FloatArray:
        """Pathwise derivative :math:`\\sum_k \\partial f/\\partial S_{t_k}\\, dS_{t_k}`.

        Args:
            paths: simulated paths, shape ``(n, m)``.
            times: their grid.
            dpaths: sensitivity of each path point to the parameter, same shape.

        Returns:
            Per-path derivative of the undiscounted payoff.

        Raises:
            UnsupportedError: if the payoff is not Lipschitz in the path, in
                which case the pathwise estimator is biased.
        """
        raise UnsupportedError(f"{type(self).__name__} has no pathwise derivative")
