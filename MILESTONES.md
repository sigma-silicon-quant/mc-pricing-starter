# Milestones

Build in order. Keep the tests green before you move on, and commit at least
once per milestone. After each milestone, write down what you built, your test
results, and any number you will quote in your README.

Notation: S0 spot, K strike, T maturity, r rate, q dividend yield, sigma
volatility, N number of paths, SE standard error.

## M1 - GBM, European options, the engine

**Build**
- `rng.make_rng` and `rng.standard_normals` (antithetic comes in M3).
- `GBM.simulate_from_normals`: exact simulation of log S on any time grid,
  `ln S_{k} = ln S_{k-1} + (r - q - sigma^2/2) dt_k + sigma sqrt(dt_k) Z_k`.
- `Model.simulate`, `EuropeanCall`, `EuropeanPut`.
- `engine.summarise`, `engine.discounted_payoffs`, `MonteCarloEngine.price`
  returning price, SE, 95% CI, number of paths and seconds.

**Acceptance criteria**
- European call and put within 3 SE of Black-Scholes for 5 parameter sets
  (ITM, ATM, OTM; short and long maturity).
- Put-call parity holds within 3 SE on the same paths.
- Same seed gives a bit-identical result; a different seed gives a different one.
- Script: log-log plot of |error| and SE vs N, with a reference slope of -1/2.

`pytest -m m1`

## M2 - Payoffs and model/payoff separation

**Build**
- `CashOrNothingCall`, `ArithmeticAsianCall`, `GeometricAsianCall`,
  `UpAndOutCall`, all discretely monitored on a user time grid.
- `analytic.asian_geometric`: closed form for the discretely monitored
  geometric Asian (log G is normal; work out its mean and variance).
- The engine must price any model x any payoff with no `if isinstance(...)`.

**Acceptance criteria**
- Geometric Asian within 3 SE of your closed form (regular and irregular grids).
- Digital within 3 SE of Black-Scholes.
- Barrier price <= vanilla; non-decreasing in H; H very high gives the vanilla.

`pytest -m m2`

## M3 - Variance reduction

**Build**
- Antithetic variates in `standard_normals`, with a standard error computed
  correctly for pairs.
- Control variates: `estimate_beta`, `TerminalPriceCV` (S_T) and
  `GeometricAsianCV` (for the arithmetic Asian), with beta from an
  independent pilot run.
- Sobol normals and the Brownian-bridge construction; `randomized_qmc_price`.
- `analytic.barrier`: continuous-monitoring up-and-out (Reiner-Rubinstein) and
  the Broadie-Glasserman-Kou shifted barrier.

**Acceptance criteria**
- A results table of variance-reduction factor = Var(plain) / Var(reduced) for
  each payoff x technique at the same seed and N. The arithmetic Asian with
  the geometric control must show a large factor (well over 10x). Report
  whatever you get, honestly, including combinations of techniques.
- Barrier: discrete-monitoring bias vs the continuous formula as monitoring
  frequency increases, and the BGK-shifted barrier closing the gap.

`pytest -m m3`

## M4 - Greeks three ways

**Build**
- `bump_and_revalue`: central differences, bump size exposed, common random
  numbers on or off, second order for gamma.
- `GBM.path_sensitivity` and payoff `pathwise` methods: pathwise delta and vega
  (European, Asian).
- `GBM.lr_score` and `likelihood_ratio`: likelihood-ratio delta and vega.

**Acceptance criteria**
- Table of delta and vega by method vs analytic (European, digital), with SE.
- Show that the pathwise delta of the digital is wrong, and explain why in
  your README.
- Bump-size sensitivity for the digital delta: too small is noisy, too large
  is biased.

`pytest -m m4`

## M5 - Heston, Numba, polish

**Build**
- `Heston.simulation_grid` and `Heston.simulate_from_normals` with
  full-truncation Euler.
- `analytic.heston_cf`: the semi-analytic call via the characteristic function
  (for validation only).
- `kernels.gbm_paths` and `kernels.heston_euler_paths` in Numba, giving the
  same paths as NumPy for the same normals.
- `scripts/benchmark.py`: NumPy vs Numba in paths per second, with first-call
  compile time reported separately.
- README with a headline plot, a validation table, a limitations section and
  "what I'd do next".

**Acceptance criteria**
- Heston MC call prices within 3 SE of the CF price across a strike strip.
- Implied-vol smile plotted from MC prices.
- CI green with all five milestones listed in `completed_milestones`.

`pytest -m m5`
