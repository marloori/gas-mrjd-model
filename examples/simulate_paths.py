"""
examples/simulate_paths.py
===========================

Runs a simulation of the MRJD model with hand-specified parameters
(i.e. no calibration to historical data -- useful for scenario analysis,
stress testing, or before you have historical data to calibrate on).

Run from the project root with:

    python examples/simulate_paths.py

Produces `outputs/simulated_paths.png`.
"""

from pathlib import Path

import numpy as np

from mrjd import (
    JumpParameters,
    MRJDModel,
    MRJDParameters,
    SeasonalParameters,
    simulate_paths,
)
from mrjd.plotting import plot_simulated_paths

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Define model parameters.
    #
    # These are illustrative, not calibrated to real GME MGAS data --
    # see examples/calibrate_and_simulate.py for a calibration workflow.
    # ------------------------------------------------------------------
    mean_level_eur_mwh = 35.0  # long-run average PSV gas price level

    seasonality = SeasonalParameters(
        level=float(np.log(mean_level_eur_mwh)),
        trend=0.0,  # no long-run drift assumed
        cos_amplitude=0.20,  # ~20% seasonal swing peak vs. mean
        sin_amplitude=0.0,  # phase pinned so winter (t=0/1) is the peak
    )

    jumps = JumpParameters(
        intensity=8.0,  # ~8 jump events per year on average
        mean=0.10,  # jumps are, on average, upward (supply-shock skew)
        std=0.15,
    )

    params = MRJDParameters(
        kappa=30.0,  # fast mean reversion: ~8-day half-life (ln2/30 * 365)
        theta=0.0,  # residual reverts to 0 (mean captured by seasonality)
        sigma=0.55,  # diffusive volatility
        jumps=jumps,
        seasonality=seasonality,
    )
    model = MRJDModel(params)
    print("Model:", model)
    print(f"Mean-reversion half-life: {params.half_life * 365.25:.1f} days")
    print(f"Seasonal peak occurs at fractional year: {seasonality.phase_peak_time_of_year:.3f}")

    # ------------------------------------------------------------------
    # 2. Simulate 1 year ahead, daily steps, 2000 Monte Carlo paths.
    # ------------------------------------------------------------------
    dt = 1.0 / 365.25  # daily steps, expressed in years
    n_steps = 365
    n_paths = 2000

    result = simulate_paths(
        model,
        x0=0.0,  # start exactly at the seasonal curve (no current deviation)
        n_steps=n_steps,
        dt=dt,
        n_paths=n_paths,
        scheme="exact",
        random_state=42,
    )

    terminal = result.terminal_prices()
    print(f"\nAfter {n_steps} days, across {n_paths} paths:")
    print(f"  mean price   = {terminal.mean():.2f} EUR/MWh")
    print(f"  median price = {np.median(terminal):.2f} EUR/MWh")
    print(f"  5th pct      = {np.quantile(terminal, 0.05):.2f} EUR/MWh")
    print(f"  95th pct     = {np.quantile(terminal, 0.95):.2f} EUR/MWh")
    frac_with_jump = result.jump_flags.any(axis=0).mean()
    print(f"  fraction of paths with >=1 jump over the year: {frac_with_jump:.1%}")

    # ------------------------------------------------------------------
    # 3. Plot and save.
    # ------------------------------------------------------------------
    OUTPUT_DIR.mkdir(exist_ok=True)
    fig = plot_simulated_paths(result, title="Simulated PSV Gas Spot Price (1Y ahead, illustrative params)")
    out_path = OUTPUT_DIR / "simulated_paths.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved plot to {out_path}")


if __name__ == "__main__":
    main()
