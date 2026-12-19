"""Random number generation: generator factory, antithetic draws, Sobol.

Every random routine in :mod:`mcpricer` takes either an integer seed or a
:class:`numpy.random.Generator`. :func:`make_rng` normalises both, so that the
same seed always produces bit-identical results.

Antithetic variates pair each draw :math:`Z` with :math:`-Z`. Paths are laid
out so that path ``i`` and path ``i + n/2`` form a pair; the engine relies on
that layout to compute a correct standard error (pairs are independent, the
two members of a pair are not).

Quasi-random (Sobol) draws come from :class:`scipy.stats.qmc.Sobol` with Owen
scrambling, mapped to normals by the inverse CDF. When the draws drive a
Brownian path, :func:`brownian_bridge_increments` assigns the first (best
distributed) Sobol coordinate to the terminal value :math:`W_T`, the next to
the midpoint, and so on, so that the low effective dimension of the problem
lines up with the best coordinates of the sequence.

References:
    - P. Glasserman, *Monte Carlo Methods in Financial Engineering* (2004),
      Sections 3.1 (Brownian bridge), 4.2 (antithetic variates), 5.2 (Sobol).
    - A. B. Owen, "Scrambling Sobol' and Niederreiter-Xing points" (1998).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
SeedLike = int | np.random.Generator | np.random.SeedSequence | None


def make_rng(seed: SeedLike) -> np.random.Generator:
    """Return a :class:`numpy.random.Generator` from a seed or an existing generator.

    Args:
        seed: an ``int``, a :class:`~numpy.random.SeedSequence`, an existing
            ``Generator`` (returned unchanged), or ``None`` (fresh OS entropy,
            non-reproducible; avoid in tests).

    Returns:
        A PCG64-backed generator.
    """
    raise NotImplementedError(
        "Milestone M1: return the Generator unchanged, otherwise numpy.random.default_rng(seed)"
    )


def spawn(seed: SeedLike, n: int) -> list[np.random.Generator]:
    """Return ``n`` statistically independent child generators of ``seed``.

    Used to give the control-variate pilot run its own stream that is
    independent of, but reproducible from, the main run's seed.
    """
    raise NotImplementedError("Milestone M3: independent child generators, e.g. Generator.spawn(n)")


def standard_normals(
    rng: np.random.Generator, shape: tuple[int, ...], antithetic: bool = False
) -> FloatArray:
    """Draw i.i.d. :math:`N(0,1)` variates, optionally as antithetic pairs.

    Args:
        rng: the generator to draw from.
        shape: output shape; ``shape[0]`` is the number of paths.
        antithetic: if ``True``, draw ``shape[0] / 2`` rows and return
            ``concat(Z, -Z)``, so row ``i`` and row ``i + n/2`` are a pair.

    Returns:
        Array of the requested shape.

    Raises:
        ValidationError: if ``antithetic`` and the number of paths is odd.
    """
    raise NotImplementedError(
        "Milestone M1: draw N(0,1); for antithetic (M3) draw n/2 rows and stack Z and -Z"
    )


def sobol_normals(n: int, dim: int, seed: SeedLike, scramble: bool = True) -> FloatArray:
    """Scrambled Sobol points mapped to standard normals by :math:`\\Phi^{-1}`.

    Args:
        n: number of points; a power of two keeps the balance properties of
            the sequence (a warning is raised by SciPy otherwise).
        dim: dimension of each point (number of time steps x factors).
        seed: seed for the Owen scrambling (one seed = one randomisation).
        scramble: apply Owen scrambling. Unscrambled points start at 0, which
            maps to :math:`-\\infty`; the first point is then skipped.

    Returns:
        Array of shape ``(n, dim)``.
    """
    raise NotImplementedError("Milestone M3: scipy.stats.qmc.Sobol with scrambling, then norm.ppf")


def brownian_bridge_increments(z: FloatArray, times: FloatArray) -> FloatArray:
    """Map normals to Brownian increments using Brownian-bridge ordering.

    Column 0 of ``z`` builds :math:`W_{t_n}`; subsequent columns fill
    midpoints by the bridge

    .. math::
        W_{t_m} \\mid W_{t_l}, W_{t_r} \\sim
        N\\!\\left(\\frac{(t_r - t_m) W_{t_l} + (t_m - t_l) W_{t_r}}{t_r - t_l},
        \\frac{(t_m - t_l)(t_r - t_m)}{t_r - t_l}\\right).

    Args:
        z: standard normals, shape ``(n_paths, n_steps)``.
        times: grid ``0 = t_0 < t_1 < ... < t_n``, length ``n_steps + 1``.

    Returns:
        Increments :math:`\\Delta W_k = W_{t_k} - W_{t_{k-1}}` divided by
        :math:`\\sqrt{\\Delta t_k}`, i.e. standard normals with the same joint
        law as ``z`` but a different assignment of coordinates to time steps.
    """
    raise NotImplementedError("Milestone M3: fill W_T first, then midpoints by the bridge formula")
