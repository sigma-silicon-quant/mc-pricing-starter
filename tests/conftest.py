"""Shared helpers for the statistical tests, and the milestone gate.

Every Monte Carlo assertion is expressed in units of the estimator's own
standard error (``n_se`` below), never as an absolute tolerance, so the tests
stay meaningful when the path count changes and do not flake.

Milestone gate: tests marked ``m1`` ... ``m5`` are automatically marked
``pending`` unless that milestone is listed in ``[tool.mcpricer]
completed_milestones`` in ``pyproject.toml``. CI runs ``pytest -m "not
pending"``. Locally, ``pytest -m m2`` runs one milestone whatever the gate says.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

N_SE = 3.0


def within_se(estimate: float, target: float, stderr: float, n_se: float = N_SE) -> bool:
    """``|estimate - target| <= n_se * stderr``."""
    return abs(estimate - target) <= n_se * stderr


def _completed() -> set[str]:
    path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    cfg = tomllib.loads(path.read_text())
    return set(cfg.get("tool", {}).get("mcpricer", {}).get("completed_milestones", []))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    done = _completed()
    for item in items:
        if item.get_closest_marker("provided"):
            continue
        milestones = {
            m.name for m in item.iter_markers() if m.name in {f"m{i}" for i in range(1, 6)}
        }
        if milestones and not milestones <= done:
            item.add_marker(pytest.mark.pending)
