"""
examples/calibrate_and_simulate.py
====================================

Full end-to-end workflow:

1. Load a historical daily gas spot price series (here: the bundled
   synthetic sample at ``data/sample_gas_prices.csv`` -- swap in a real
   GME MGAS/PSV price history CSV with the same two-column format to use
   real data, see :func:`mrjd.data.load_price_series`).
2. Calibrate the MRJD model to it (:func:`mrjd.calibration.calibrate`).
3. Print a calibration report.
4. Simulate forward from the last observed price.
5. Save diagnostic plots.

Run from the project root with:

    python examples/calibrate_and_simulate.py
"""

from pathlib import Path

import numpy as np

from mrjd import MRJDModel, calibrate, load_price_series, simulate_paths, write_sample_csv
from mrjd.plotting import (
    plot_calibration_vs_history,
    plot_jump_detection,
    plot_seasonality_fit,
    plot_simulated_paths,
)
from mrjd.utils import to_year_fraction

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "sample_gas_prices.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Load historical data (generate the bundled sample if missing).
    # ------------------------------------------------------------------
    if not DATA_PATH.exists():
        print(f"No sample data found at {DATA_PATH}, generating one...")
        write_sample_csv(DATA_PATH)

    price = load_price_series(DATA_PATH, date_col="date", price_col="price")
    print(f"Loaded {len(price)} daily observations: {price.index[0].date()} -> {price.index[-1].date()}")

    # ------------------------------------------------------------------
    # 2. Calibrate.
    # ------------------------------------------------------------------
    params, seasonal_fit, reversion_fit = calibrate(price, threshold_n_std=3.0)
    model = MRJDModel(params)

    # ------------------------------------------------------------------
    # 3. Calibration report.
    # ------------------------------------------------------------------
    print("\n--- Calibration report ---------------------------------------")
    print(f"Seasonality R^2                 : {seasonal_fit.r_squared:.3f}")
    print(f"Seasonal amplitude (log units)   : {seasonal_fit.params.amplitude:.4f}")
    print(f"Seasonal peak time of year       : {seasonal_fit.params.phase_peak_time_of_year:.3f} "
          f"(0.0/1.0 = Jan 1st)")
    print(f"kappa (mean-reversion speed)     : {reversion_fit.kappa:.3f} / year")
    print(f"Mean-reversion half-life         : {np.log(2) / reversion_fit.kappa * 365.25:.1f} days")
    print(f"theta (long-run residual mean)   : {reversion_fit.theta:.4f}")
    print(f"sigma (diffusive volatility)     : {reversion_fit.sigma:.4f} / sqrt(year)")
    print(f"AR(1)/OU regression R^2          : {reversion_fit.ar1_r_squared:.3f}")
    print(f"Jumps detected                   : {reversion_fit.n_jumps_detected} "
          f"(threshold = {reversion_fit.jump_threshold} std devs)")
    print(f"Jump intensity (lambda)          : {reversion_fit.jumps.intensity:.2f} / year")
    print(f"Jump mean size (log units)       : {reversion_fit.jumps.mean:.4f}")
    print(f"Jump std (log units)             : {reversion_fit.jumps.std:.4f}")
    print(f"\nFull model: {model}")

    # ------------------------------------------------------------------
    # 4. Simulate forward 6 months from the last observed price.
    # ------------------------------------------------------------------
    t = to_year_fraction(price.index)
    t_last = t[-1]
    log_last_price = np.log(price.iloc[-1])
    x0 = log_last_price - model.seasonal_component(np.array([t_last]))[0]

    dt = 1.0 / 365.25
    n_steps = 182  # ~6 months
    forward_result = simulate_paths(
        model, x0=x0, n_steps=n_steps, dt=dt, n_paths=3000, scheme="exact",
        t0=t_last, random_state=7,
    )

    terminal = forward_result.terminal_prices()
    print("\n--- 6-month-ahead forecast -------------------------------------")
    print(f"Last observed price               : {price.iloc[-1]:.2f} EUR/MWh")
    print(f"Simulated median (+6M)             : {np.median(terminal):.2f} EUR/MWh")
    print(f"Simulated 5-95% range (+6M)        : "
          f"[{np.quantile(terminal, 0.05):.2f}, {np.quantile(terminal, 0.95):.2f}] EUR/MWh")

    # ------------------------------------------------------------------
    # 5. In-sample goodness-of-fit simulation (re-simulate over history).
    # ------------------------------------------------------------------
    x0_hist = np.log(price.iloc[0]) - model.seasonal_component(np.array([t[0]]))[0]
    hist_result = simulate_paths(
        model, x0=x0_hist, n_steps=len(price) - 1, dt=dt, n_paths=500,
        scheme="exact", t0=t[0], random_state=1,
    )

    # ------------------------------------------------------------------
    # 6. Plots.
    # ------------------------------------------------------------------
    OUTPUT_DIR.mkdir(exist_ok=True)

    fig1 = plot_seasonality_fit(price, seasonal_fit)
    fig1.savefig(OUTPUT_DIR / "seasonality_fit.png", dpi=150)

    fig2 = plot_jump_detection(seasonal_fit, reversion_fit)
    fig2.savefig(OUTPUT_DIR / "jump_detection.png", dpi=150)

    fig3 = plot_simulated_paths(
        forward_result, title="6-Month-Ahead Simulated Gas Spot Price"
    )
    fig3.savefig(OUTPUT_DIR / "forward_simulation.png", dpi=150)

    fig4 = plot_calibration_vs_history(price, hist_result)
    fig4.savefig(OUTPUT_DIR / "in_sample_fit.png", dpi=150)

    print(f"\nSaved 4 diagnostic plots to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
