# Monte Carlo Pricing Library - starter template

**Quant projects that get you hired, Project 01** · by Darshan Ahire, Tailwise Risk.

A Monte Carlo pricer is the one project that touches everything a quant
interview probes: probability (convergence, the 1/sqrt(N) law, confidence
intervals), numerical methods (exact vs Euler schemes, discretisation bias),
derivatives maths (Black-Scholes, barriers, Asians, Heston) and software
engineering (clean model/payoff separation, deterministic seeding, tests that
don't flake, profiling). Built properly, it gives you something concrete to
talk about for 45 minutes with a quant developer, a quant researcher or a
risk quant, and a GitHub repo that proves you can ship.

This template gives you the package layout, the public API (every class and
function signature, with the maths in the docstrings) and **98 tests grouped
by milestone**. Every function body raises `NotImplementedError("Milestone Mx:
...")`. Your job is to make the tests pass, one milestone at a time. The
Black-Scholes module (`mcpricer.analytic.black_scholes`) ships implemented:
it is the benchmark you validate against.

## Use the template

1. Click **Use this template** on GitHub and create your own repository.
2. Clone it and set up an environment (Python 3.11+):

   ```bash
   python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -e ".[dev]"
   ```
3. Read [MILESTONES.md](MILESTONES.md) and start with M1.

## Run the tests

```bash
pytest -m m1                  # one milestone (m1 ... m5)
pytest -m "m1 or m2"          # several
pytest -m "not slow"          # everything except the long statistical test
pytest                        # everything
```

Each milestone's tests fail until you implement it. That is expected.

**CI and the milestone gate.** CI (`.github/workflows/ci.yml`) runs ruff,
black, mypy and `pytest -m "not pending and not slow"`. A test is `pending`
until its milestone is listed in `pyproject.toml`:

```toml
[tool.mcpricer]
completed_milestones = ["m1", "m2"]
```

Out of the box only the provided Black-Scholes tests run, so CI is green.
Add a milestone when it passes locally, and CI then holds you to it.

## What you'll build

| Milestone | What | Tests |
|---|---|---|
| M1 | GBM exact simulation, European call/put, engine with SE and CI | `tests/test_m1_*.py` |
| M2 | Digital, arithmetic/geometric Asian, up-and-out barrier; any model x any payoff | `tests/test_m2_payoffs.py` |
| M3 | Antithetic and control variates, Sobol + Brownian bridge, BGK barrier correction | `tests/test_m3_variance_reduction.py` |
| M4 | Greeks: bump-and-revalue with CRN, pathwise, likelihood ratio | `tests/test_m4_greeks.py` |
| M5 | Heston (full-truncation Euler) vs characteristic function, Numba kernels | `tests/test_m5_heston.py` |

Statistical tests compare Monte Carlo estimates with closed forms in units of
the estimator's own standard error, so they pass for any correct
implementation and do not flake. Do not loosen a tolerance to get green: if a
test fails, your pricer is telling you something.

## Rules of the road

- Python only. Dependencies: numpy, scipy, numba, matplotlib, pandas, pytest.
- Every random routine takes a seed or a `numpy.random.Generator`; same seed, same answer.
- Vectorised NumPy by default; Numba only where your benchmark proves it helps.
- Every number in your README should come from a script in your repo that reproduces it.
  `scripts/README.md` lists the reports worth producing.

---

Want the full build pack - detailed brief, the 20 interview questions you'll
be asked on this project with model answers, common mistakes, and a code
review? → [https://topmate.io/darshan_ahire](https://topmate.io/darshan_ahire)
