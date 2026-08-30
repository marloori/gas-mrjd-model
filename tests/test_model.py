import numpy as np
import pytest

from mrjd.model import JumpParameters, MRJDModel, MRJDParameters, SeasonalParameters


def test_parameters_validate_positive_kappa():
    with pytest.raises(ValueError):
        MRJDParameters(kappa=0.0)
    with pytest.raises(ValueError):
        MRJDParameters(kappa=-1.0)


def test_parameters_validate_nonnegative_sigma():
    with pytest.raises(ValueError):
        MRJDParameters(sigma=-0.1)


def test_jump_parameters_validate():
    with pytest.raises(ValueError):
        JumpParameters(intensity=-1.0)
    with pytest.raises(ValueError):
        JumpParameters(std=-1.0)


def test_half_life_matches_formula():
    params = MRJDParameters(kappa=10.0)
    assert params.half_life == pytest.approx(np.log(2) / 10.0)


def test_seasonal_component_periodic():
    seasonal = SeasonalParameters(level=1.0, trend=0.0, cos_amplitude=0.3, sin_amplitude=0.1)
    # f(t) should be periodic with period 1 (year) when trend=0.
    t0 = 0.37
    assert seasonal.evaluate(np.array([t0])) == pytest.approx(seasonal.evaluate(np.array([t0 + 1.0])))


def test_seasonal_amplitude_and_peak_consistent():
    seasonal = SeasonalParameters(level=0.0, trend=0.0, cos_amplitude=0.5, sin_amplitude=0.0)
    # cos amplitude only => amplitude = 0.5, peak at t=0
    assert seasonal.amplitude == pytest.approx(0.5)
    assert seasonal.phase_peak_time_of_year == pytest.approx(0.0, abs=1e-9)
    # value at the reported peak should equal level + amplitude
    peak_val = seasonal.evaluate(np.array([seasonal.phase_peak_time_of_year]))[0]
    assert peak_val == pytest.approx(seasonal.level + seasonal.amplitude, abs=1e-9)


def test_ou_conditional_mean_reverts_toward_theta():
    params = MRJDParameters(kappa=50.0, theta=2.0, sigma=0.1)
    model = MRJDModel(params)
    # Starting far from theta, mean after a long time should be close to theta.
    mean_far_future = model.ou_conditional_mean(x0=10.0, dt=5.0)  # 5 years, kappa=50 => essentially converged
    assert mean_far_future == pytest.approx(2.0, abs=1e-6)
    # At dt=0, mean should equal x0.
    assert model.ou_conditional_mean(x0=10.0, dt=0.0) == pytest.approx(10.0)


def test_ou_conditional_variance_positive_and_bounded_by_stationary():
    params = MRJDParameters(kappa=5.0, theta=0.0, sigma=0.4)
    model = MRJDModel(params)
    var_short = model.ou_conditional_variance(dt=0.01)
    var_long = model.ou_conditional_variance(dt=100.0)
    stationary = model.stationary_variance()
    assert var_short > 0
    assert var_long == pytest.approx(stationary, rel=1e-6)
    assert var_short < var_long


def test_expected_price_is_exp_of_expected_log_price():
    params = MRJDParameters(kappa=10.0, theta=0.0, sigma=0.3,
                             seasonality=SeasonalParameters(level=np.log(30.0)))
    model = MRJDModel(params)
    t = np.array([0.0, 0.5, 1.0])
    np.testing.assert_allclose(model.expected_price(t), np.exp(model.expected_log_price(t)))
