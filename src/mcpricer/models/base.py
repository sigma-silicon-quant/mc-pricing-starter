"""Abstract model interface.

A model knows how to turn standard normal draws into asset paths observed on a
caller-supplied time grid. It knows nothing about payoffs: the engine combines
any :class:`Model` with any :class:`~mcpricer.payoffs.base.Payoff`.

Path array convention used everywhere in the package::

    paths.shape == (n_paths, len(times))   # paths[:, 0] == spot
    times[0] == 0.0, strictly increasing

Models are frozen dataclasses so that a bumped copy for bump-and-revalue Greeks
is one :func:`dataclasses.replace` call away.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import numpy as np
import numpy.typing as npt

from mcpricer.exceptions import ValidationError
from mcpricer.rng import FloatArray, SeedLike

Backend = Literal["numpy", "numba"]
IntArray = npt.NDArray[np.intp]


def validate_times(times: FloatArray | list[float] | tuple[float, ...]) -> FloatArray:
    """Return ``times`` as a float array after checking the grid convention.

    Raises:
        ValidationError: if the grid does not start at 0, is not strictly
            increasing, or has fewer than two points.
    """
    t = np.asarray(times, dtype=np.float64)
    if t.ndim != 1 or t.size < 2:
        raise ValidationError("time grid must be 1-D with at least two points")
    if t[0] != 0.0:
        raise ValidationError("time grid must start at t=0")
    if np.any(np.diff(t) <= 0.0):
        raise ValidationError("time grid must be strictly increasing")
    return t


class Model(ABC):
    """Risk-neutral model of a single underlying with continuous yield ``dividend``."""

    spot: float
    rate: float
    dividend: float

    @property
    @abstractmethod
    def n_factors(self) -> int:
        """Number of independent Brownian drivers per time step."""

    def simulation_grid(self, times: FloatArray) -> tuple[FloatArray, IntArray]:
        """Return the internal stepping grid and the indices of ``times`` within it.

        The default is to step exactly on the requested grid (correct for models
        with an exact transition law such as GBM). Discretised models override
        this to insert sub-steps.
        """
        return times, np.arange(times.size)

    def n_normals(self, times: FloatArray) -> tuple[int, int]:
        """Shape ``(n_steps, n_factors)`` of the normals needed per path."""
        grid, _ = self.simulation_grid(validate_times(times))
        return grid.size - 1, self.n_factors

    def simulate(
        self,
        n_paths: int,
        times: FloatArray | list[float],
        rng: SeedLike,
        antithetic: bool = False,
    ) -> FloatArray:
        """Simulate ``n_paths`` asset paths observed on ``times``.

        Args:
            n_paths: number of paths (even if ``antithetic``).
            times: observation grid, starting at 0.
            rng: seed or generator.
            antithetic: mirror the normals; path ``i`` pairs with ``i + n/2``.

        Returns:
            Array of shape ``(n_paths, len(times))``.
        """
        raise NotImplementedError(
            "Milestone M1: draw normals of shape (n, steps, factors); call simulate_from_normals"
        )

    @abstractmethod
    def simulate_from_normals(self, z: FloatArray, times: FloatArray) -> FloatArray:
        """Deterministic map from normals ``z`` of shape ``(n, steps, factors)`` to paths."""

    def discount(self, maturity: float) -> float:
        """Risk-free discount factor :math:`e^{-rT}`."""
        return float(np.exp(-self.rate * maturity))

    def forward(self, maturity: float) -> float:
        """Forward price :math:`S_0 e^{(r-q)T}`."""
        return float(self.spot * np.exp((self.rate - self.dividend) * maturity))
