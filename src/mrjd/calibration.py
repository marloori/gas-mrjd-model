"""
calibration.py
===============

Estimate :class:`mrjd.model.MRJDParameters` from a historical daily gas
spot price series (e.g. GME MGAS / MGP-GAS PSV reference prices).

The calibration proceeds in three well-separated, inspectable stages. This
"threshold" / "two-step" approach is the standard, transparent way to fit
jump-diffusion models without resorting to a full (harder to debug)
joint MLE or particle-filter estimation, and is widely used in the energy
derivatives literature (Ball & Torous (1983) jump detection; Cartea &
Figueroa (2005) for power/gas spot models):

1. **Seasonality** (:func:`fit_seasonality`): regress ``log(S_t)`` on a
   constant, a linear trend, and an annual sin/cos pair via OLS. The
   residual of this regression is the deseasonalised log-price ``X_t``.

2. **Jump detection & mean reversion** (:func:`fit_jumps_and_reversion`):
   - First pass: fit an AR(1)/OU regression to the *full* residual series
     to get a preliminary volatility estimate.
   - Flag "extreme" daily changes in ``X_t`` (beyond
     ``threshold_n_std`` standard deviations of the preliminary residual
     changes) as jumps. This is the Ball-Torous threshold method.
   - Estimate jump intensity ``lambda`` as (number of flagged
     jumps) / (total time span in years), and fit ``mu_J``, ``sigma_J``
     from the flagged jump sizes.
   - Re-fit the AR(1)/OU regression using only the *non-jump* increments,
     giving a "cleaned" estimate of ``kappa``, ``theta``, ``sigma`` that is
     not inflated by the jumps.

3. **Assembly** (:func:`calibrate`): package the three sets of estimates
   into a single :class:`mrjd.model.MRJDParameters` object.

All functions operate on a :class:`pandas.Series` indexed by
``pandas.DatetimeIndex`` (or accept raw arrays of year-fractions + prices),
so they can be used standalone/unit-tested independently of pandas-heavy
data plumbing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .model import JumpParameters, MRJDParameters, SeasonalParameters
from .utils import to_year_fraction


@dataclass
class SeasonalFitResult:
    """Output of :func:`fit_seasonality`."""

    params: SeasonalParameters
    residual: pd.Series  # deseasonalised log price, X_t
    r_squared: float


def fit_seasonality(log_price: pd.Series) -> SeasonalFitResult:
    """Fit the deterministic seasonal curve ``f(t) = c + b t + a1 cos(2 pi t)
    + a2 sin(2 pi t)`` to a log-price series via ordinary least squares.

    Parameters
    ----------
    log_price : pd.Series
        Natural log of the daily spot price, indexed by DatetimeIndex.

    Returns
    -------
    SeasonalFitResult
        Fitted :class:`SeasonalParameters`, the residual series
        ``X_t = log_price - f(t)``, and the regression R-squared (as a
        diagnostic -- for gas this is typically modest, since most of the
        variance is idiosyncratic/mean-reverting/jumpy, not seasonal).
    """
    if not isinstance(log_price.index, pd.DatetimeIndex):
        raise TypeError("log_price must be indexed by a pandas DatetimeIndex.")

    t = to_year_fraction(log_price.index)
    y = log_price.values.astype(float)

    design = np.column_stack(
        [np.ones_like(t), t, np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)]
    )
    coeffs, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    c, b, a1, a2 = coeffs

    fitted = design @ coeffs
    residual = y - fitted
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    params = SeasonalParameters(
        level=float(c), trend=float(b), cos_amplitude=float(a1), sin_amplitude=float(a2)
    )
    residual_series = pd.Series(residual, index=log_price.index, name="X_t")
    return SeasonalFitResult(params=params, residual=residual_series, r_squared=r_squared)


@dataclass
class ReversionJumpFitResult:
    """Output of :func:`fit_jumps_and_reversion`."""

    kappa: float
    theta: float
    sigma: float
    jumps: JumpParameters
    n_jumps_detected: int
    jump_threshold: float
    ar1_r_squared: float


def _ar1_ou_regression(x: np.ndarray, x_next: np.ndarray, dt: float) -> Tuple[float, float, float, float]:
    """Regress ``x_next = a + b * x`` (OLS) and map the AR(1) coefficients
    to OU parameters (kappa, theta, sigma) via the exact discretisation:

    .. math::

        b = e^{-\\kappa\\, dt}, \\quad a = \\theta (1 - b), \\quad
        \\mathrm{Var}(\\text{residual}) = \\sigma^2 \\frac{1-b^2}{2\\kappa}

    Returns (kappa, theta, sigma, r_squared).
    """
    design = np.column_stack([np.ones_like(x), x])
    coeffs, _, _, _ = np.linalg.lstsq(design, x_next, rcond=None)
    a, b = coeffs
    fitted = design @ coeffs
    resid = x_next - fitted
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((x_next - x_next.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # Guard against b outside (0, 1), which would make kappa undefined or
    # negative (can happen with very noisy/short data). Clip to a tiny
    # positive value below 1 so kappa stays finite and positive.
    b_clipped = float(np.clip(b, 1e-6, 1 - 1e-6))
    kappa = -np.log(b_clipped) / dt
    theta = a / (1 - b_clipped)
    resid_var = float(np.var(resid, ddof=2))
    # sigma^2 = resid_var * 2*kappa / (1 - b^2)
    denom = 1 - b_clipped**2
    sigma2 = resid_var * (2 * kappa) / denom if denom > 0 else resid_var / dt
    sigma = float(np.sqrt(max(sigma2, 0.0)))
    return float(kappa), float(theta), sigma, r_squared


def fit_jumps_and_reversion(
    residual: pd.Series,
    threshold_n_std: float = 3.0,
    max_iterations: int = 5,
) -> ReversionJumpFitResult:
    """Estimate jump parameters and (jump-cleaned) mean-reversion parameters
    from the deseasonalised log-price residual ``X_t``, using the
    Ball-Torous threshold method.

    Parameters
    ----------
    residual : pd.Series
        Deseasonalised log-price residual ``X_t`` (output of
        :func:`fit_seasonality`), indexed by DatetimeIndex.
    threshold_n_std : float, default 3.0
        Number of standard deviations beyond which a daily change in
        ``X_t`` is classified as a jump. 3.0 is a common, conservative
        choice; lower it (e.g. 2.0) to detect more, smaller jumps.
    max_iterations : int, default 5
        The threshold depends on the (jump-free) volatility, which itself
        depends on which points are excluded as jumps -- so we iterate
        the detect -> re-estimate loop until the set of flagged jumps
        stops changing (or ``max_iterations`` is reached).

    Returns
    -------
    ReversionJumpFitResult
    """
    t = to_year_fraction(residual.index)
    x = residual.values.astype(float)
    # Irregular spacing is possible (missing days/holidays); use the actual
    # per-step dt rather than assuming a fixed calendar step.
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError("residual index must be strictly increasing in time.")

    x_prev, x_next = x[:-1], x[1:]

    # --- Iterative threshold jump detection -------------------------------
    is_jump = np.zeros_like(dt, dtype=bool)
    for _ in range(max_iterations):
        keep = ~is_jump
        # Fit OU on non-jump increments only (weighted-free; dt roughly
        # constant for daily data so a single pooled regression is fine).
        kappa, theta, sigma, r2 = _ar1_ou_regression(x_prev[keep], x_next[keep], float(np.median(dt[keep])))

        # Predicted increment mean/std under the fitted OU model, per step
        # (accounting for each step's own dt).
        pred_mean = theta + (x_prev - theta) * np.exp(-kappa * dt)
        step_std = sigma * np.sqrt((1 - np.exp(-2 * kappa * dt)) / (2 * kappa))
        step_std = np.where(step_std > 0, step_std, np.finfo(float).eps)

        standardised = (x_next - pred_mean) / step_std
        new_is_jump = np.abs(standardised) > threshold_n_std

        if np.array_equal(new_is_jump, is_jump):
            is_jump = new_is_jump
            break
        is_jump = new_is_jump

    # Final clean fit (paranoia: recompute once more with final jump set).
    keep = ~is_jump
    kappa, theta, sigma, r2 = _ar1_ou_regression(x_prev[keep], x_next[keep], float(np.median(dt[keep])))

    # --- Jump parameter estimation -----------------------------------------
    jump_sizes = x_next[is_jump] - (theta + (x_prev[is_jump] - theta) * np.exp(-kappa * dt[is_jump]))
    n_jumps = int(is_jump.sum())
    total_years = float(t[-1] - t[0])
    intensity = n_jumps / total_years if total_years > 0 else 0.0

    if n_jumps >= 2:
        jump_mean = float(np.mean(jump_sizes))
        jump_std = float(np.std(jump_sizes, ddof=1))
    elif n_jumps == 1:
        jump_mean = float(jump_sizes[0])
        jump_std = float(sigma)  # fall back to diffusive scale, can't estimate std from 1 pt
    else:
        jump_mean = 0.0
        jump_std = 0.0

    jumps = JumpParameters(intensity=intensity, mean=jump_mean, std=jump_std)

    return ReversionJumpFitResult(
        kappa=kappa,
        theta=theta,
        sigma=sigma,
        jumps=jumps,
        n_jumps_detected=n_jumps,
        jump_threshold=threshold_n_std,
        ar1_r_squared=r2,
    )


def calibrate(
    price: pd.Series,
    threshold_n_std: float = 3.0,
) -> Tuple[MRJDParameters, SeasonalFitResult, ReversionJumpFitResult]:
    """End-to-end calibration: fit seasonality, then mean reversion + jumps
    on the deseasonalised residual.

    Parameters
    ----------
    price : pd.Series
        Historical daily spot price level (EUR/MWh), indexed by
        DatetimeIndex. Must be strictly positive.
    threshold_n_std : float, default 3.0
        Passed through to :func:`fit_jumps_and_reversion`.

    Returns
    -------
    (MRJDParameters, SeasonalFitResult, ReversionJumpFitResult)
        The assembled model parameters, plus the intermediate fit results
        (useful for diagnostics/plotting -- see :mod:`mrjd.plotting`).
    """
    if (price <= 0).any():
        raise ValueError("price series must be strictly positive (it is log-transformed).")

    log_price = np.log(price)
    seasonal_fit = fit_seasonality(log_price)
    reversion_fit = fit_jumps_and_reversion(seasonal_fit.residual, threshold_n_std=threshold_n_std)

    params = MRJDParameters(
        kappa=reversion_fit.kappa,
        theta=reversion_fit.theta,
        sigma=reversion_fit.sigma,
        jumps=reversion_fit.jumps,
        seasonality=seasonal_fit.params,
    )
    return params, seasonal_fit, reversion_fit
