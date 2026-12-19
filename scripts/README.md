# Scripts to write

Every number in your README should come from a script here that reproduces it.
Write one script per report and save its outputs to `reports/`:

| Script | Produces |
|---|---|
| `m1_convergence.py` | European prices vs Black-Scholes table; put-call parity table; log-log plot of error and SE vs N |
| `m2_payoffs.py` | every payoff priced by one engine, with benchmarks where they exist; barrier price vs H |
| `m3_variance_reduction.py` | variance-reduction factor table; Sobol vs pseudo-random; barrier bias vs monitoring frequency with BGK |
| `m4_greeks.py` | delta/vega by method vs analytic; digital bump-size plot |
| `m5_heston.py` | Heston strike strip vs CF; implied-vol smile plot |
| `benchmark.py` | NumPy vs Numba paths per second, compile time separate |
| `run_all.py` | runs everything above |

Fix the seed in every script so the numbers in your README never drift.
