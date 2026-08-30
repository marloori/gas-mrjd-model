import numpy as np
import pandas as pd
import pytest

from mrjd.calibration import calibrate, fit_jumps_and_reversion, fit_seasonality
from mrjd.data import generate_synthetic_gas_prices
from mrjd.model import JumpParameters, MRJDModel, MRJDParameters, SeasonalParameters
from mrjd.simulate import simulate_paths


def test_fit_seasonality_recovers_known_curve():
    """Generate a purely deterministic seasonal series (no noise) and check
    the OLS fit recovers the true coefficients essentially exactly."""
    dates = pd.date_range("2020-01-01", periods=365 * 3, freq="D")
    t = (dates - dates[0]).total_seconds() / 86400.0 / 365.25
    true_c, true_b, true_a1, true_a2 = 3.5, 0.02, 0.15, -0.05
    log_price = pd.Series(
        true_c + true_b * t + true_a1 * np.cos(2 * np.pi * t) + true_a2 * np.sin(2 * np.pi * t),
        index=dates,
    )
    fit = fit_seasonality(log_price)
    assert fit.r_squared > 0.999
    assert fit.params.level == pytest.approx(true_c, abs=1e-6)
    assert fit.params.trend == pytest.approx(true_b, abs=1e-6)
    assert fit.params.cos_amplitude == pytest.approx(true_a1, abs=1e-6)
    assert fit.params.sin_amplitude == pytest.approx(true_a2, abs=1e-6)
    # Residual should be ~zero everywhere.
    assert np.allclose(fit.residual.values, 0.0, atol=1e-6)


def test_fit_seasonality_requires_datetime_index():
    log_price = pd.Series([1.0, 2.0, 3.0])  # default RangeIndex, not datetime
    with pytest.raises(TypeError):
        fit_seasonality(log_price)


def test_fit_jumps_and_reversion_recovers_pure_ou_parameters():
    """Simulate a pure OU process (no jumps) with known kappa/theta/sigma,
    then check the calibration routine recovers them reasonably well."""
    true_kappa, true_theta, true_sigma = 15.0, 0.3, 0.4
    params = MRJDParameters(
        kappa=true_kappa, theta=true_theta, sigma=true_sigma,
        jumps=JumpParameters(intensity=0.0, mean=0.0, std=0.0),
        seasonality=SeasonalParameters(level=0.0),
    )
    model = MRJDModel(params)
    dt = 1 / 365.25
    n_steps = 365 * 5
    result = simulate_paths(model, x0=true_theta, n_steps=n_steps, dt=dt, n_paths=1,
                             scheme="exact", random_state=99)

    dates = pd.date_range("2018-01-01", periods=n_steps + 1, freq="D")
    residual = pd.Series(result.log_residuals[:, 0], index=dates)

    fit = fit_jumps_and_reversion(residual, threshold_n_std=3.0)

    assert fit.kappa == pytest.approx(true_kappa, rel=0.25)
    assert fit.theta == pytest.approx(true_theta, abs=0.1)
    assert fit.sigma == pytest.approx(true_sigma, rel=0.15)
    # With no jumps injected, very few (ideally zero) should be falsely flagged.
    assert fit.n_jumps_detected < 0.02 * n_steps


def test_fit_jumps_and_reversion_detects_injected_jumps():
    """Simulate an OU + jump process and check the detected jump count is
    in the right ballpark relative to the true intensity, and that the
    estimated jump mean/std are directionally correct."""
    true_kappa, true_theta, true_sigma = 20.0, 0.0, 0.3
    true_intensity, true_jump_mean, true_jump_std = 15.0, 0.15, 0.10
    params = MRJDParameters(
        kappa=true_kappa, theta=true_theta, sigma=true_sigma,
        jumps=JumpParameters(intensity=true_intensity, mean=true_jump_mean, std=true_jump_std),
        seasonality=SeasonalParameters(level=0.0),
    )
    model = MRJDModel(params)
    dt = 1 / 365.25
    n_steps = 365 * 6
    result = simulate_paths(model, x0=0.0, n_steps=n_steps, dt=dt, n_paths=1,
                             scheme="exact", random_state=7)

    dates = pd.date_range("2016-01-01", periods=n_steps + 1, freq="D")
    residual = pd.Series(result.log_residuals[:, 0], index=dates)
    fit = fit_jumps_and_reversion(residual, threshold_n_std=3.0)

    total_years = n_steps * dt
    true_expected_jumps = true_intensity * total_years
    # Detection is imperfect (small jumps missed, occasionally a large
    # diffusive move flagged) -- allow a wide but meaningful tolerance.
    assert fit.n_jumps_detected == pytest.approx(true_expected_jumps, rel=0.5)
    assert fit.jumps.mean > 0  # correct sign recovered
    assert fit.jumps.std > 0


def test_calibrate_end_to_end_on_synthetic_data_runs_and_returns_valid_params():
    price = generate_synthetic_gas_prices(n_days=365 * 4, seed=1)
    model_params, seasonal_fit, reversion_fit = calibrate(price)

    assert model_params.kappa > 0
    assert model_params.sigma >= 0
    assert model_params.jumps.intensity >= 0
    assert model_params.jumps.std >= 0
    # Sanity: half-life should be a plausible number of days for gas
    # (mean reversion on the order of days to a few months, not decades).
    half_life_days = model_params.half_life * 365.25
    assert 0 < half_life_days < 3650


def test_calibrate_rejects_nonpositive_prices():
    dates = pd.date_range("2020-01-01", periods=10, freq="D")
    price = pd.Series([10, 20, -5, 15, 10, 10, 10, 10, 10, 10], index=dates, dtype=float)
    with pytest.raises(ValueError):
        calibrate(price)
