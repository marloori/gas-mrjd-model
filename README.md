# mrjd-gas-model

A small, thoroughly-documented Python project implementing a **mean-reverting
jump-diffusion (MRJD) model** to simulate the spot price of natural gas
traded on the Italian gas market.

## A note on terminology (IPEX vs. MGAS)

**IPEX** (Italian Power Exchange) is the name of GME's **electricity**
exchange. Natural gas in Italy is traded on GME's separate gas markets —
**MGAS** (the gas spot market) / **MGP-GAS** (its day-ahead segment) — at the
**PSV** ("Punto di Scambio Virtuale", virtual trading point). Both the power
exchange (IPEX) and the gas markets (MGAS) are organised and managed by the
same operator, **GME (Gestore dei Mercati Energetici)**. This project targets
the **PSV/MGAS gas spot price**; "IPEX" is kept in the project's informal
description only because that's how the market is often colloquially
referenced, but the code and docs consistently talk about the *GME gas spot
market (MGAS/PSV)*.

## Why this model

Gas (and power) spot prices behave very differently from equities:

1. **Mean reversion** — prices are anchored by production/storage/import
   economics and revert to a "normal" level rather than random-walking away.
2. **Seasonality** — heating demand makes gas prices swing predictably
   through the year (higher in winter).
3. **Jumps** — supply disruptions, extreme cold snaps, or geopolitical shocks
   (e.g. the 2021–2022 European gas crisis) cause sudden, often asymmetric,
   large price moves that a pure diffusion cannot reproduce.

This project implements the standard academic/industry answer to these three
facts: a **seasonal, mean-reverting, jump-diffusion** process, in the style
of Clewlow & Strickland's (Clewlow, L. and Strickland, C. SSRN (1999)) and 
Cartea & Figueroa's (Cartea, A. and Figueroa, M. G. Appl. Math. Fin. 12, 4 
(2005)) spot price models for energy markets.

## The model

The log spot price is decomposed as

```
ln S(t) = f(t) + X(t)
```

- `f(t)` — a deterministic seasonal curve (annual sinusoid + linear trend).
- `X(t)` — a stochastic residual following a mean-reverting jump-diffusion
  (Ornstein-Uhlenbeck + compound Poisson jumps):

```
dX(t) = kappa * (theta - X(t)) dt + sigma dW(t) + dJ(t)

J(t) = sum_{i=1}^{N(t)} Y_i,   N(t) ~ Poisson(lambda * t),   Y_i ~ N(mu_J, sigma_J^2)
```

| Symbol      | Meaning                                             |
|-------------|------------------------------------------------------|
| `kappa`     | mean-reversion speed (`1/kappa` = characteristic time)|
| `theta`     | long-run mean of the residual (usually ≈ 0)          |
| `sigma`     | diffusive volatility                                  |
| `lambda`    | jump intensity (expected jumps per year)              |
| `mu_J`      | mean jump size (log-price units)                      |
| `sigma_J`   | jump size standard deviation                          |

The spot price is recovered as `S(t) = exp(f(t) + X(t))`.

Full mathematical documentation, including the exact (bias-free) transition
density used for simulation, lives in the docstrings of
[`src/mrjd/model.py`](src/mrjd/model.py) and
[`src/mrjd/simulate.py`](src/mrjd/simulate.py).

## Project structure

```
gas-mrjd-model/
├── README.md                       <- you are here
├── requirements.txt
├── pyproject.toml                  <- pip-installable package (pip install -e .)
├── pytest.ini
├── src/mrjd/
│   ├── __init__.py                 <- public API
│   ├── model.py                    <- SDE definition & parameters (the "what")
│   ├── simulate.py                 <- Monte Carlo path generation (the "how")
│   ├── calibration.py              <- fit parameters from historical prices
│   ├── data.py                     <- CSV loading + synthetic sample data
│   ├── plotting.py                 <- matplotlib diagnostics
│   └── utils.py                    <- date/time-fraction helpers
├── examples/
│   ├── simulate_paths.py           <- simulate with hand-chosen parameters
│   └── calibrate_and_simulate.py   <- full calibrate -> simulate -> plot workflow
├── data/
│   └── sample_gas_prices.csv       <- bundled synthetic daily price series
└── tests/
    ├── test_model.py
    ├── test_simulate.py
    └── test_calibration.py
```

## Installation

```bash
git clone <this-repo-url>
cd gas-mrjd-model
python -m venv .venv && source .venv/bin/activate     # optional but recommended
pip install -r requirements.txt
pip install -e .                                       # makes `import mrjd` work anywhere
```

## Quick start

```python
from mrjd import MRJDModel, MRJDParameters, simulate_paths
from mrjd.plotting import plot_simulated_paths

model = MRJDModel(MRJDParameters())   # illustrative defaults
result = simulate_paths(model, x0=0.0, n_steps=252, dt=1/365.25, n_paths=2000, random_state=0)

fig = plot_simulated_paths(result)
fig.savefig("paths.png")
```

### Run the bundled examples

```bash
python examples/simulate_paths.py            # scenario simulation, hand-set parameters
python examples/calibrate_and_simulate.py     # calibrate to (synthetic) history, then simulate
```

Both scripts write PNG diagnostics to `outputs/`.

### Run the tests

```bash
pip install pytest
pytest
```

Tests include a **round-trip recovery check**: simulate data from a model
with known parameters, calibrate on that simulated data, and verify the
calibration recovers the true parameters within statistical tolerance. This
is the most important test in the suite — it validates that simulation and
calibration are mutually consistent.

## Using real GME MGAS / PSV data

No real market data ships with this repo (for licensing reasons — GME/data
vendors control redistribution of their price series). To use real data:

1. Obtain a daily PSV/MGAS reference price history (GME publishes
   historical data on its market-data portal, https://www.mercatoelettrico.org;
   licensed vendors such as Refinitiv/ICIS/S&P Global Platts also carry it).
2. Save it as a two-column CSV: `date,price` (any pandas-parseable date
   format; price in EUR/MWh).
3. Point the calibration workflow at it:

```python
from mrjd import load_price_series, calibrate, MRJDModel

price = load_price_series("path/to/your_mgas_history.csv")
params, seasonal_fit, reversion_fit = calibrate(price)
model = MRJDModel(params)
```

Until then, `examples/calibrate_and_simulate.py` auto-generates a synthetic
sample series (`data/sample_gas_prices.csv`) by simulating the model itself,
so the full workflow is runnable immediately with no external data
dependency.

## Calibration methodology

Calibration follows a transparent, three-stage "threshold" approach (the
Ball & Torous (1983) jump-detection idea, applied to the OU+jump model as in
Cartea & Figueroa (2005)):

1. **Seasonality** — OLS regression of `ln(price)` on `[1, t, cos(2πt),
   sin(2πt)]`. Residual = deseasonalised log-price `X(t)`.
2. **Jump detection & mean reversion** — iteratively:
   a. Fit an AR(1) regression `X(t+dt) = a + b·X(t)` on the non-jump points,
      mapped to `(kappa, theta, sigma)` via the exact OU discretisation.
   b. Flag daily changes more than `N` standard deviations from the fitted
      model as jumps (default `N=3`).
   c. Repeat until the flagged set stabilises.
3. **Jump parameters** — `lambda` = (jumps detected) / (years of data);
   `mu_J`, `sigma_J` = sample mean/std of the flagged jump sizes.

See [`src/mrjd/calibration.py`](src/mrjd/calibration.py) for the full
implementation and docstrings, and
[`examples/calibrate_and_simulate.py`](examples/calibrate_and_simulate.py)
for a worked example with a printed calibration report and diagnostic plots
(seasonality fit, jump detection, forward simulation fan chart, in-sample
goodness-of-fit).

## Simulation methodology

- The diffusive (OU) part is simulated using its **exact transition
  density** by default (`scheme="exact"`), so there is no time-discretisation
  bias regardless of step size — not an Euler approximation. An Euler-Maruyama
  scheme (`scheme="euler"`) is also provided for comparison/teaching.
- Jumps are simulated exactly: the number of jump events in each step is
  drawn from a Poisson distribution with mean `lambda * dt`, and jump sizes
  are drawn i.i.d. Normal and summed — this has no discretisation error
  either, since compound Poisson increments over disjoint intervals are
  independent and exactly simulable.
- Antithetic variates are optionally supported for the diffusive part to
  reduce Monte Carlo variance (`antithetic=True`).

## Limitations & disclaimer

- The bundled `data/sample_gas_prices.csv` is **synthetic** (generated by
  simulating this very model with illustrative parameters) — it is provided
  only to make the calibration workflow runnable out of the box. It does
  **not** reflect real GME MGAS/PSV prices and must not be used for any real
  analysis or decision-making.
- This is a modelling/educational tool, not investment or trading advice.
  Real spot-price modelling for risk or pricing purposes should involve
  further validation (out-of-sample backtesting, comparison against forward
  curves, stress testing of jump/seasonality assumptions, etc.) and, ideally,
  domain-expert review.
- The Normal-jump-size assumption is a simplification; real gas price spikes
  are sometimes better described by asymmetric or fat-tailed jump
  distributions. The `JumpParameters` dataclass can be extended (e.g. to a
  two-sided or log-normal jump size distribution) if you need this — see the
  docstring in `src/mrjd/model.py` for where to plug it in.

## License

MIT — see the parameters/authorship in `pyproject.toml`; add a `LICENSE`
file with your name before publishing if you want an explicit license file
on GitHub.
