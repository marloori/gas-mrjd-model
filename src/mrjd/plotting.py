"""
plotting.py
============

Matplotlib-based visualisation helpers for:

* Simulated price paths + fan chart of quantiles (:func:`plot_simulated_paths`).
* Historical price vs. fitted seasonal curve (:func:`plot_seasonality_fit`).
* Deseasonalised residual with detected jumps highlighted
  (:func:`plot_jump_detection`).

Each function returns the matplotlib ``Figure`` object rather than calling
``plt.show()``, so callers (scripts, notebooks, tests) can decide whether to
display, save, or further modify the figure.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .calibration import ReversionJumpFitResult, SeasonalFitResult
from .simulate import SimulationResult
from .utils import to_year_fraction


def plot_simulated_paths(
    result: SimulationResult,
    n_sample_paths: int = 30,
    title: str = "Simulated Gas Spot Price Paths",
    ylabel: str = "Price (EUR/MWh)",
) -> plt.Figure:
    """Plot a handful of individual simulated paths plus a fan chart of the
    5-95%, 25-75% quantile bands and the median across all paths.

    Parameters
    ----------
    result : SimulationResult
        Output of :func:`mrjd.simulate.simulate_paths`.
    n_sample_paths : int, default 30
        Number of individual (thin, semi-transparent) paths to overlay on
        top of the fan chart, for visual texture.
    """
    fig, ax = plt.subplots(figsize=(11, 6))

    quantiles = result.price_quantiles((0.05, 0.25, 0.5, 0.75, 0.95))
    t = result.times

    ax.fill_between(t, quantiles[0.05], quantiles[0.95], color="tab:blue", alpha=0.15, label="5-95% band")
    ax.fill_between(t, quantiles[0.25], quantiles[0.75], color="tab:blue", alpha=0.30, label="25-75% band")
    ax.plot(t, quantiles[0.5], color="tab:blue", lw=2, label="Median")

    n_paths = result.prices.shape[1]
    n_show = min(n_sample_paths, n_paths)
    rng = np.random.default_rng(0)
    idx = rng.choice(n_paths, size=n_show, replace=False)
    for i in idx:
        ax.plot(t, result.prices[:, i], color="grey", alpha=0.25, lw=0.7)

    ax.set_title(title)
    ax.set_xlabel("Time (years)")
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_seasonality_fit(
    price: pd.Series,
    seasonal_fit: SeasonalFitResult,
    title: str = "Historical Price vs. Fitted Seasonal Curve",
) -> plt.Figure:
    """Overlay the historical price series with the fitted deterministic
    seasonal component ``exp(f(t))``, to visually assess whether the annual
    sinusoid captures the dominant seasonal pattern (winter-peaking demand
    for gas)."""
    t = to_year_fraction(price.index)
    seasonal_price = np.exp(seasonal_fit.params.evaluate(t))

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(price.index, price.values, color="tab:grey", lw=0.8, alpha=0.7, label="Historical price")
    ax.plot(price.index, seasonal_price, color="tab:red", lw=2, label="Fitted seasonal curve exp(f(t))")
    ax.set_title(f"{title}  (R\u00b2={seasonal_fit.r_squared:.3f})")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_jump_detection(
    seasonal_fit: SeasonalFitResult,
    reversion_fit: ReversionJumpFitResult,
    title: str = "Deseasonalised Residual and Detected Jumps",
) -> plt.Figure:
    """Plot the deseasonalised log-price residual ``X_t`` with the
    detected jump dates marked, as a visual sanity check on the threshold
    jump-detection step of :func:`mrjd.calibration.fit_jumps_and_reversion`.
    """
    residual = seasonal_fit.residual
    t = to_year_fraction(residual.index)
    dt = np.diff(t)
    x = residual.values
    x_prev, x_next = x[:-1], x[1:]

    k, theta = reversion_fit.kappa, reversion_fit.theta
    pred_mean = theta + (x_prev - theta) * np.exp(-k * dt)
    sigma = reversion_fit.sigma
    step_std = sigma * np.sqrt((1 - np.exp(-2 * k * dt)) / (2 * k))
    step_std = np.where(step_std > 0, step_std, np.finfo(float).eps)
    standardised = (x_next - pred_mean) / step_std
    is_jump = np.abs(standardised) > reversion_fit.jump_threshold

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(residual.index, residual.values, color="tab:blue", lw=0.9, label="Deseasonalised residual X_t")
    jump_dates = residual.index[1:][is_jump]
    jump_values = residual.values[1:][is_jump]
    ax.scatter(jump_dates, jump_values, color="tab:red", zorder=5, label=f"Detected jumps (n={is_jump.sum()})")
    ax.axhline(theta, color="black", lw=0.8, linestyle="--", label="Fitted long-run mean (theta)")
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Residual (log-price units)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_calibration_vs_history(
    price: pd.Series,
    result: SimulationResult,
    title: str = "Historical Prices vs. Model-Implied Simulation Envelope",
) -> plt.Figure:
    """Overlay historical prices with the simulated fan chart from a model
    calibrated to (and re-simulated over) the same period -- a quick
    visual goodness-of-fit check: the historical path should mostly stay
    within the simulated quantile bands."""
    fig, ax = plt.subplots(figsize=(11, 6))
    quantiles = result.price_quantiles((0.05, 0.5, 0.95))
    dates = price.index[0] + pd.to_timedelta(result.times * 365.25, unit="D")

    ax.fill_between(dates, quantiles[0.05], quantiles[0.95], color="tab:blue", alpha=0.20, label="5-95% simulated band")
    ax.plot(dates, quantiles[0.5], color="tab:blue", lw=1.5, label="Simulated median")
    ax.plot(price.index, price.values, color="black", lw=0.9, label="Historical price")

    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig
