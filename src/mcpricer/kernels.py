"""Numba kernels for path generation.

These are drop-in replacements for the vectorised NumPy code in
:mod:`mcpricer.models`: same inputs (pre-drawn normals), same outputs, bit for
bit up to floating-point summation order. Random numbers are drawn outside the
kernels with NumPy's generator so that the NumPy and Numba backends consume the
identical stream and the seed contract holds for both.

Whether the kernels are worth using is decided by ``scripts/benchmark.py``;
see ``reports/benchmark.md``. The first call of each kernel triggers JIT
compilation, which is reported separately from the steady-state timing.

References:
    - Numba documentation, "Automatic parallelization with @jit" (``prange``).
"""

from __future__ import annotations

from numba import njit

from mcpricer.rng import FloatArray


@njit(parallel=True, cache=False)
def gbm_paths(
    spot: float, drift: FloatArray, vol_sqrt_dt: FloatArray, z: FloatArray
) -> FloatArray:  # pragma: no cover - exercised through GBM(backend="numba")
    """Exact GBM paths: :math:`\\ln S_{k} = \\ln S_{k-1} + \\mu_k + s_k Z_k`.

    Args:
        spot: :math:`S_0`.
        drift: :math:`(r - q - \\sigma^2/2)\\Delta t_k`, shape ``(steps,)``.
        vol_sqrt_dt: :math:`\\sigma\\sqrt{\\Delta t_k}`, shape ``(steps,)``.
        z: normals, shape ``(n_paths, steps)``, C-contiguous.

    Returns:
        Paths of shape ``(n_paths, steps + 1)``.
    """
    raise NotImplementedError("Milestone M5: loop over paths with prange, accumulate log S")


@njit(parallel=True, cache=False)
def heston_euler_paths(
    spot: float,
    v0: float,
    mu: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    dt: FloatArray,
    z: FloatArray,
    keep: FloatArray,
) -> FloatArray:  # pragma: no cover - exercised through Heston(backend="numba")
    """Full-truncation Euler for Heston in log-price; see :mod:`mcpricer.models.heston`.

    Args:
        spot, v0: initial price and variance.
        mu: :math:`r - q`.
        kappa, theta, xi, rho: Heston parameters.
        dt: fine-grid step sizes, shape ``(steps,)``.
        z: normals, shape ``(n_paths, steps, 2)``, C-contiguous.
        keep: indices (as float) of fine-grid points to return.

    Returns:
        Prices at the ``keep`` points, shape ``(n_paths, len(keep))``.
    """
    raise NotImplementedError(
        "Milestone M5: same scheme as Heston.simulate_from_normals, one path per prange iteration"
    )
