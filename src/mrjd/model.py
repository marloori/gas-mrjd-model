"""
model.py
========

Core mathematical model: a **mean-reverting jump-diffusion** (MRJD) process for
the log-spot-price of natural gas traded on the Italian gas spot market
(MGAS / MGP-GAS, at the PSV virtual trading point, operated by GME — the
company that also runs the Italian Power Exchange, IPEX).

Why this model?
----------------
Commodity spot prices — and gas in particular — exhibit three stylised facts
that a plain Geometric Brownian Motion cannot reproduce:

1. **Mean reversion**: prices tend to revert towards a "normal" level set by
   the marginal cost of supply/storage, rather than drifting off to infinity.
2. **Seasonality**: gas demand (and hence price) is strongly driven by
   temperature / heating-degree-days, producing a repeating annual pattern.
3. **Spikes (jumps)**: supply disruptions, extreme weather, or geopolitical
   shocks (e.g. the 2021-2022 European gas crisis) cause sudden, large,
   often asymmetric price jumps that a continuous diffusion cannot capture.

This is the same family of models used in the academic and industry
literature for power and gas spot prices (see e.g. Clewlow & Strickland,
*Energy Derivatives* (2000); Cartea & Figueroa, *Pricing in Electricity
Markets: A Mean Reverting Jump Diffusion Model with Seasonality* (2005)).

Mathematical specification
---------------------------
Let ``S_t`` be the gas spot price (EUR/MWh) at time ``t`` (time measured in
years). We model the **log price** decomposed into a deterministic seasonal
component and a stochastic mean-reverting jump-diffusion component:

.. math::

    \\ln S_t = f(t) + X_t

where:

* ``f(t)`` is a deterministic seasonal function (annual sinusoid + linear
  trend), see :meth:`MRJDModel.seasonal_component`.
* ``X_t`` is the stochastic residual, following an Ornstein-Uhlenbeck (OU)
  process driven by Brownian motion **plus** a compound Poisson jump
  process:

.. math::

    dX_t = \\kappa(\\theta - X_t)\\, dt + \\sigma\\, dW_t + dJ_t

with:

* ``kappa`` (:math:`\\kappa > 0`): speed of mean reversion. Larger values
  mean the process reverts to its long-run level faster. ``1/kappa`` is
  the characteristic mean-reversion timescale (in years).
* ``theta`` (:math:`\\theta`): long-run mean level of the deseasonalised
  log-price process (typically calibrated to be ~0, since the mean level
  is already captured by ``f(t)``).
* ``sigma`` (:math:`\\sigma > 0`): instantaneous (diffusive) volatility.
* ``W_t``: standard Brownian motion.
* ``J_t``: a compound Poisson process,

  .. math::

        J_t = \\sum_{i=1}^{N_t} Y_i, \\qquad N_t \\sim \\text{Poisson}(\\lambda t),
        \\qquad Y_i \\overset{iid}{\\sim} \\mathcal{N}(\\mu_J, \\sigma_J^2)

  representing sudden shocks to the log-price. ``lambda`` is the annualised
  jump intensity (expected number of jumps per year), and each jump size is
  drawn from a Normal distribution with mean ``mu_J`` and standard deviation
  ``sigma_J``. For gas, jumps are typically calibrated with ``mu_J > 0``
  (upward supply-shock spikes are more common/larger than downward demand
  collapses), but the model supports any sign.

The spot price is then recovered as ``S_t = exp(f(t) + X_t)``.

This module only defines the *model* (parameters + deterministic pieces).
Path simulation lives in :mod:`mrjd.simulate`, and parameter estimation from
historical data lives in :mod:`mrjd.calibration`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class SeasonalParameters:
    """Deterministic seasonal component ``f(t)`` of the log-price.

    We use a single annual harmonic plus a linear trend, which is the
    standard low-parameter choice for gas/power seasonality:

    .. math::

        f(t) = c + b\\,t + a_1 \\cos(2\\pi t) + a_2 \\sin(2\\pi t)

    with ``t`` measured in **years** (fractional). The cosine/sine pair is
    equivalent to a single amplitude/phase sinusoid
    ``A * cos(2*pi*t - phi)`` but is linear in parameters, which makes it
    trivial to fit by ordinary least squares (see
    :func:`mrjd.calibration.fit_seasonality`).

    Attributes
    ----------
    level : float
        Constant term ``c`` (roughly the long-run average log-price).
    trend : float
        Linear trend ``b`` (log-price units per year). Set to 0 to disable.
    cos_amplitude : float
        Coefficient ``a_1`` on ``cos(2*pi*t)``.
    sin_amplitude : float
        Coefficient ``a_2`` on ``sin(2*pi*t)``.
    """

    level: float = 0.0
    trend: float = 0.0
    cos_amplitude: float = 0.0
    sin_amplitude: float = 0.0

    def evaluate(self, t: np.ndarray) -> np.ndarray:
        """Evaluate ``f(t)`` at (fractional-year) times ``t``."""
        t = np.asarray(t, dtype=float)
        return (
            self.level
            + self.trend * t
            + self.cos_amplitude * np.cos(2 * np.pi * t)
            + self.sin_amplitude * np.sin(2 * np.pi * t)
        )

    @property
    def amplitude(self) -> float:
        """Peak-to-mean amplitude of the annual sinusoid,
        ``sqrt(a_1^2 + a_2^2)``."""
        return float(np.hypot(self.cos_amplitude, self.sin_amplitude))

    @property
    def phase_peak_time_of_year(self) -> float:
        """Fractional year (0=Jan 1st, 1=next Jan 1st) at which the seasonal
        component reaches its maximum. Useful sanity check: for gas this
        should land in the Northern-Hemisphere winter (~0.0 or ~1.0)."""
        # f(t) restricted to the periodic part is A*cos(2*pi*t - phi) with
        # phi = atan2(a2, a1). Peak occurs when 2*pi*t = phi (mod 2*pi).
        phi = np.arctan2(self.sin_amplitude, self.cos_amplitude)
        peak = phi / (2 * np.pi)
        return float(peak % 1.0)


@dataclass
class JumpParameters:
    """Compound-Poisson jump component of the log-price residual.

    Attributes
    ----------
    intensity : float
        Annualised jump intensity ``lambda`` (expected number of jumps per
        year). E.g. ``lambda=4`` means, on average, 4 jump events per year.
    mean : float
        Mean jump size ``mu_J`` (in log-price units). Positive values bias
        jumps upward (price spikes), as is typical for gas.
    std : float
        Standard deviation of jump size ``sigma_J`` (log-price units).
    """

    intensity: float = 4.0
    mean: float = 0.05
    std: float = 0.08

    def __post_init__(self) -> None:
        if self.intensity < 0:
            raise ValueError("Jump intensity (lambda) must be non-negative.")
        if self.std < 0:
            raise ValueError("Jump standard deviation must be non-negative.")


@dataclass
class MRJDParameters:
    """Full parameter set of the mean-reverting jump-diffusion model.

    Attributes
    ----------
    kappa : float
        Mean-reversion speed (> 0). ``1/kappa`` = characteristic
        reversion time, in years.
    theta : float
        Long-run mean of the deseasonalised log-price residual ``X_t``.
        Usually calibrated close to 0 because the mean level of the
        log-price is captured by the seasonal component ``f(t)``.
    sigma : float
        Diffusive volatility (> 0) of ``X_t``, in log-price units per
        sqrt(year).
    jumps : JumpParameters
        Compound-Poisson jump specification.
    seasonality : SeasonalParameters
        Deterministic seasonal component ``f(t)`` of the log-price.
    """

    kappa: float = 20.0
    theta: float = 0.0
    sigma: float = 0.6
    jumps: JumpParameters = field(default_factory=JumpParameters)
    seasonality: SeasonalParameters = field(default_factory=SeasonalParameters)

    def __post_init__(self) -> None:
        if self.kappa <= 0:
            raise ValueError("kappa (mean-reversion speed) must be > 0.")
        if self.sigma < 0:
            raise ValueError("sigma (diffusive volatility) must be >= 0.")

    @property
    def half_life(self) -> float:
        """Mean-reversion half-life in years: time for a deviation from
        ``theta`` to decay by half, ``ln(2)/kappa``."""
        return float(np.log(2) / self.kappa)


class MRJDModel:
    """Mean-reverting jump-diffusion model for a commodity spot price.

    This class is a thin, convenient wrapper around :class:`MRJDParameters`
    that exposes the deterministic pieces of the model (seasonal curve,
    drift, expected/variance of the OU component) needed by the simulation
    and calibration modules. It does **not** itself draw random numbers;
    see :mod:`mrjd.simulate` for Monte Carlo path generation.

    Parameters
    ----------
    params : MRJDParameters
        The calibrated (or hand-chosen) model parameters.

    Examples
    --------
    >>> from mrjd.model import MRJDModel, MRJDParameters, JumpParameters, SeasonalParameters
    >>> params = MRJDParameters(
    ...     kappa=25.0, theta=0.0, sigma=0.55,
    ...     jumps=JumpParameters(intensity=6.0, mean=0.10, std=0.12),
    ...     seasonality=SeasonalParameters(level=np.log(35.0), trend=0.0,
    ...                                     cos_amplitude=0.18, sin_amplitude=0.0),
    ... )
    >>> model = MRJDModel(params)
    >>> model.expected_price(t=0.5)  # doctest: +SKIP
    """

    def __init__(self, params: MRJDParameters):
        self.params = params

    # ------------------------------------------------------------------
    # Deterministic building blocks
    # ------------------------------------------------------------------
    def seasonal_component(self, t: np.ndarray) -> np.ndarray:
        """Deterministic seasonal log-price curve ``f(t)`` (see module
        docstring). ``t`` is fractional years since the simulation start."""
        return self.params.seasonality.evaluate(t)

    def ou_conditional_mean(self, x0: float, dt: float) -> float:
        """Conditional mean of the OU component ``X_{t+dt} | X_t = x0``
        (diffusion part only, jumps have zero mean drift unless mu_J != 0
        and are handled separately, see :mod:`mrjd.simulate`).

        .. math:: E[X_{t+dt}|X_t] = \\theta + (x_0 - \\theta) e^{-\\kappa\\, dt}
        """
        k, theta = self.params.kappa, self.params.theta
        return theta + (x0 - theta) * np.exp(-k * dt)

    def ou_conditional_variance(self, dt: float) -> float:
        """Conditional variance of the OU diffusion component over a step
        of length ``dt`` (years), using the **exact** discretisation of the
        Ornstein-Uhlenbeck SDE (not an Euler approximation):

        .. math::

            \\mathrm{Var}[X_{t+dt}|X_t] = \\sigma^2 \\frac{1 - e^{-2\\kappa\\,dt}}{2\\kappa}
        """
        k, sigma = self.params.kappa, self.params.sigma
        return sigma**2 * (1 - np.exp(-2 * k * dt)) / (2 * k)

    def jump_compensator(self) -> float:
        """Expected instantaneous drift contribution of the jump process,
        ``lambda * mu_J`` (per year). Not added back into the drift by
        default (we simulate the raw process), but exposed for users who
        want a risk-neutral / martingale-corrected variant."""
        j = self.params.jumps
        return j.intensity * j.mean

    def stationary_variance(self) -> float:
        """Long-run (stationary) variance of the diffusion-only component
        of ``X_t`` (ignores jump contribution to variance), ``sigma^2 /
        (2*kappa)``. Useful as a quick sanity-check scale for ``theta``
        deviations."""
        k, sigma = self.params.kappa, self.params.sigma
        return sigma**2 / (2 * k)

    def expected_log_price(self, t: np.ndarray, x0: float = None) -> np.ndarray:
        """Expected log-price at time ``t`` (years from simulation start),
        given the process starts at the stationary/central level (or at
        ``x0`` if provided). Ignores jump-induced drift (see
        :meth:`jump_compensator` if ``mu_J != 0`` and you need the drift
        correction)."""
        x0 = self.params.theta if x0 is None else x0
        x_mean = self.params.theta + (x0 - self.params.theta) * np.exp(
            -self.params.kappa * np.asarray(t, dtype=float)
        )
        return self.seasonal_component(t) + x_mean

    def expected_price(self, t: np.ndarray, x0: float = None) -> np.ndarray:
        """Convenience: ``exp(expected_log_price(t))``. Note this is *not*
        exactly ``E[S_t]`` (Jensen's inequality + jump convexity), just a
        useful point estimate / sanity check. Use Monte Carlo
        (:mod:`mrjd.simulate`) for the true expectation."""
        return np.exp(self.expected_log_price(t, x0))

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        p = self.params
        return (
            f"MRJDModel(kappa={p.kappa:.4g}, theta={p.theta:.4g}, "
            f"sigma={p.sigma:.4g}, half_life={p.half_life:.3g}y, "
            f"jump_intensity={p.jumps.intensity:.4g}/y, "
            f"jump_mean={p.jumps.mean:.4g}, jump_std={p.jumps.std:.4g}, "
            f"seasonal_amplitude={p.seasonality.amplitude:.4g})"
        )
