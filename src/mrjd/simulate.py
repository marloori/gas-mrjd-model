"""
simulate.py
============

Monte Carlo path generation for the :class:`mrjd.model.MRJDModel`.

Two discretisation schemes are provided for the diffusive (OU) part:

* ``"exact"`` (default, recommended): uses the closed-form transition
  density of the Ornstein-Uhlenbeck process, so there is **no time-
  discretisation bias** in the diffusive component, no matter how large
  ``dt`` is (see :meth:`mrjd.model.MRJDModel.ou_conditional_mean` /
  ``ou_conditional_variance``).
* ``"euler"``: standard Euler-Maruyama discretisation. Included for
  comparison / teaching purposes and because it generalises trivially if
  you later swap in a non-linear drift (e.g. CIR-type
  level-dependent volatility).

In both cases, jumps are simulated exactly: over a step of length ``dt``
the number of jump events ``dN ~ Poisson(lambda * dt)`` is drawn, and if
``dN > 0`` the sum of ``dN`` iid Normal(mu_J, sigma_J) draws is added to the
log-price residual. This is exact (no discretisation error) because a
compound Poisson process has independent, exactly-simulable increments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .model import MRJDModel


@dataclass
class SimulationResult:
    """Container for the output of :func:`simulate_paths`.

    Attributes
    ----------
    times : np.ndarray, shape (n_steps + 1,)
        Simulation grid, in fractional years from t=0 (today).
    prices : np.ndarray, shape (n_steps + 1, n_paths)
        Simulated spot price paths, ``S_t = exp(f(t) + X_t)``.
    log_residuals : np.ndarray, shape (n_steps + 1, n_paths)
        The stochastic residual ``X_t`` (deseasonalised log-price) for
        each path -- useful for diagnostics and re-calibration checks.
    jump_flags : np.ndarray of bool, shape (n_steps, n_paths)
        Whether at least one jump occurred in the interval
        ``(times[i], times[i+1]]`` for each path.
    """

    times: np.ndarray
    prices: np.ndarray
    log_residuals: np.ndarray
    jump_flags: np.ndarray

    def price_quantiles(self, quantiles=(0.05, 0.25, 0.5, 0.75, 0.95)) -> dict:
        """Cross-sectional (across paths) quantiles of the price at each
        time step. Returns a dict {quantile: np.ndarray of shape (n_steps+1,)}."""
        return {q: np.quantile(self.prices, q, axis=1) for q in quantiles}

    def terminal_prices(self) -> np.ndarray:
        """Prices at the final simulated time, shape (n_paths,)."""
        return self.prices[-1, :]


def simulate_paths(
    model: MRJDModel,
    x0: float,
    n_steps: int,
    dt: float,
    n_paths: int = 1000,
    scheme: Literal["exact", "euler"] = "exact",
    t0: float = 0.0,
    antithetic: bool = False,
    random_state: int | np.random.Generator | None = None,
) -> SimulationResult:
    """Simulate Monte Carlo paths of the mean-reverting jump-diffusion model.

    Parameters
    ----------
    model : MRJDModel
        Calibrated (or hand-specified) model.
    x0 : float
        Initial value of the deseasonalised log-price residual ``X_0``.
        If you have today's observed spot price ``S_0``, set
        ``x0 = log(S_0) - model.seasonal_component(t0)``.
    n_steps : int
        Number of time steps to simulate.
    dt : float
        Step size, in **years** (e.g. ``dt = 1/365`` for daily steps).
    n_paths : int, default 1000
        Number of independent Monte Carlo paths.
    scheme : {"exact", "euler"}, default "exact"
        Discretisation scheme for the diffusive component (see module
        docstring). Jumps are always simulated exactly regardless of scheme.
    t0 : float, default 0.0
        Calendar time (in fractional years, consistent with the seasonal
        component's time origin) corresponding to step 0. Use this to line
        up the seasonal curve with a specific calendar start date -- see
        :func:`mrjd.utils.date_to_year_fraction`.
    antithetic : bool, default False
        If True, uses antithetic variates for the Brownian increments
        (pairs each draw ``Z`` with ``-Z``) to reduce Monte Carlo variance
        of the diffusive part. ``n_paths`` must be even; jump randomness is
        *not* antithetically paired (jumps are discrete events, pairing
        them antithetically does not reduce variance the same way).
    random_state : int, np.random.Generator, or None
        Seed or generator for reproducibility.

    Returns
    -------
    SimulationResult
    """
    if n_paths <= 0 or n_steps <= 0 or dt <= 0:
        raise ValueError("n_paths, n_steps and dt must all be positive.")
    if antithetic and n_paths % 2 != 0:
        raise ValueError("antithetic=True requires an even n_paths.")

    rng = np.random.default_rng(random_state)
    p = model.params

    times = t0 + dt * np.arange(n_steps + 1)
    X = np.empty((n_steps + 1, n_paths))
    X[0, :] = x0
    jump_flags = np.zeros((n_steps, n_paths), dtype=bool)

    # Pre-compute the exact-scheme conditional variance (constant across
    # steps since dt is fixed), and Euler-scheme increment std.
    exact_var = model.ou_conditional_variance(dt)
    exact_std = np.sqrt(exact_var)
    euler_std = p.sigma * np.sqrt(dt)

    for i in range(n_steps):
        x_prev = X[i, :]

        # --- Diffusive / mean-reverting increment -----------------------
        if antithetic:
            half = n_paths // 2
            z_half = rng.standard_normal(half)
            z = np.concatenate([z_half, -z_half])
        else:
            z = rng.standard_normal(n_paths)

        if scheme == "exact":
            x_diffusion = model.ou_conditional_mean(x_prev, dt) + exact_std * z
        elif scheme == "euler":
            drift = p.kappa * (p.theta - x_prev) * dt
            x_diffusion = x_prev + drift + euler_std * z
        else:
            raise ValueError(f"Unknown scheme '{scheme}'. Use 'exact' or 'euler'.")

        # --- Jump increment (compound Poisson, simulated exactly) -------
        n_jumps = rng.poisson(lam=p.jumps.intensity * dt, size=n_paths)
        jump_flags[i, :] = n_jumps > 0
        jump_sum = np.zeros(n_paths)
        paths_with_jumps = np.nonzero(n_jumps > 0)[0]
        for path_idx in paths_with_jumps:
            k = n_jumps[path_idx]
            jump_sum[path_idx] = rng.normal(
                loc=p.jumps.mean, scale=p.jumps.std, size=k
            ).sum()

        X[i + 1, :] = x_diffusion + jump_sum

    seasonal = model.seasonal_component(times)[:, None]  # (n_steps+1, 1)
    log_prices = seasonal + X
    prices = np.exp(log_prices)

    return SimulationResult(
        times=times, prices=prices, log_residuals=X, jump_flags=jump_flags
    )


def simulate_single_path(
    model: MRJDModel,
    x0: float,
    n_steps: int,
    dt: float,
    scheme: Literal["exact", "euler"] = "exact",
    t0: float = 0.0,
    random_state: int | np.random.Generator | None = None,
) -> SimulationResult:
    """Convenience wrapper around :func:`simulate_paths` for a single path
    (``n_paths=1``)."""
    return simulate_paths(
        model,
        x0=x0,
        n_steps=n_steps,
        dt=dt,
        n_paths=1,
        scheme=scheme,
        t0=t0,
        random_state=random_state,
    )
