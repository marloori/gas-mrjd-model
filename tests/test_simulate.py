import numpy as np
import pytest

from mrjd.model import JumpParameters, MRJDModel, MRJDParameters, SeasonalParameters
from mrjd.simulate import simulate_paths, simulate_single_path


@pytest.fixture
def no_jump_model():
    # A pure mean-reverting diffusion (no jumps) for testing the diffusive
    # part of the simulator in isolation against the known analytic moments.
    params = MRJDParameters(
        kappa=20.0, theta=1.0, sigma=0.5,
        jumps=JumpParameters(intensity=0.0, mean=0.0, std=0.0),
        seasonality=SeasonalParameters(level=0.0),
    )
    return MRJDModel(params)


def test_output_shapes():
    params = MRJDParameters()
    model = MRJDModel(params)
    result = simulate_paths(model, x0=0.0, n_steps=50, dt=1 / 365.25, n_paths=200, random_state=0)
    assert result.times.shape == (51,)
    assert result.prices.shape == (51, 200)
    assert result.log_residuals.shape == (51, 200)
    assert result.jump_flags.shape == (50, 200)


def test_prices_are_positive():
    params = MRJDParameters()
    model = MRJDModel(params)
    result = simulate_paths(model, x0=0.0, n_steps=100, dt=1 / 365.25, n_paths=500, random_state=1)
    assert np.all(result.prices > 0)


def test_no_jump_model_matches_analytic_moments(no_jump_model):
    """With zero jump intensity, the terminal distribution of X_t is exactly
    Normal(mean, var) given by the OU transition density -- check the Monte
    Carlo estimate matches to a reasonable statistical tolerance."""
    dt = 1 / 365.25
    n_steps = 200
    n_paths = 20000
    result = simulate_paths(
        no_jump_model, x0=0.0, n_steps=n_steps, dt=dt, n_paths=n_paths,
        scheme="exact", random_state=123,
    )
    t_total = n_steps * dt
    expected_mean = no_jump_model.ou_conditional_mean(0.0, t_total)
    expected_var = no_jump_model.params.theta  # placeholder, overwritten below
    # Analytic variance after t_total using the exact discretisation formula
    # applied over the *whole* horizon in one shot (valid since OU is Markov
    # and the exact scheme is unbiased at every step -> unbiased over any dt).
    k, sigma = no_jump_model.params.kappa, no_jump_model.params.sigma
    expected_var = sigma**2 * (1 - np.exp(-2 * k * t_total)) / (2 * k)

    terminal_X = result.log_residuals[-1, :]
    sample_mean = terminal_X.mean()
    sample_var = terminal_X.var(ddof=1)

    # Standard error of the mean estimate; allow a generous 6-sigma band to
    # keep the test robust against RNG variation while still being a
    # meaningful check.
    se_mean = np.sqrt(expected_var / n_paths)
    assert sample_mean == pytest.approx(expected_mean, abs=6 * se_mean)

    # Variance estimate: relative tolerance is sufficient given n_paths.
    assert sample_var == pytest.approx(expected_var, rel=0.05)


def test_jump_frequency_matches_intensity():
    """Over many paths and a long enough horizon, the empirical average
    number of jumps per path should be close to lambda * T."""
    intensity = 10.0
    params = MRJDParameters(
        kappa=5.0, theta=0.0, sigma=0.2,
        jumps=JumpParameters(intensity=intensity, mean=0.0, std=0.05),
    )
    model = MRJDModel(params)
    dt = 1 / 365.25
    n_steps = 365  # 1 year
    n_paths = 2000
    result = simulate_paths(model, x0=0.0, n_steps=n_steps, dt=dt, n_paths=n_paths, random_state=5)

    n_jumps_per_path = result.jump_flags.sum(axis=0)  # approx (rare double-jumps in one step undercount slightly)
    empirical_rate = n_jumps_per_path.mean()
    assert empirical_rate == pytest.approx(intensity, rel=0.15)


def test_zero_volatility_and_zero_jumps_is_deterministic():
    params = MRJDParameters(
        kappa=5.0, theta=0.0, sigma=0.0,
        jumps=JumpParameters(intensity=0.0, mean=0.0, std=0.0),
        seasonality=SeasonalParameters(level=0.0),
    )
    model = MRJDModel(params)
    result = simulate_paths(model, x0=3.0, n_steps=10, dt=0.1, n_paths=5, random_state=0)
    # All paths should be identical (no randomness at all).
    for i in range(1, 5):
        np.testing.assert_allclose(result.prices[:, 0], result.prices[:, i])
    # And should match the analytic deterministic OU decay exactly.
    analytic_x = params.theta + (3.0 - params.theta) * np.exp(-params.kappa * result.times)
    np.testing.assert_allclose(result.log_residuals[:, 0], analytic_x, atol=1e-10)


def test_antithetic_requires_even_paths():
    params = MRJDParameters()
    model = MRJDModel(params)
    with pytest.raises(ValueError):
        simulate_paths(model, x0=0.0, n_steps=5, dt=0.01, n_paths=3, antithetic=True)


def test_simulate_single_path_shape():
    params = MRJDParameters()
    model = MRJDModel(params)
    result = simulate_single_path(model, x0=0.0, n_steps=20, dt=1 / 365.25, random_state=0)
    assert result.prices.shape == (21, 1)


def test_euler_vs_exact_scheme_close_for_small_dt():
    """For small dt, Euler-Maruyama should closely approximate the exact
    scheme in distribution (sanity check that both schemes are internally
    consistent, not a strict numerical equality)."""
    params = MRJDParameters(kappa=5.0, theta=0.0, sigma=0.3,
                             jumps=JumpParameters(intensity=0.0))
    model = MRJDModel(params)
    dt = 1 / (365.25 * 10)  # very fine steps
    n_steps = 500
    n_paths = 5000
    exact = simulate_paths(model, x0=0.0, n_steps=n_steps, dt=dt, n_paths=n_paths,
                            scheme="exact", random_state=1)
    euler = simulate_paths(model, x0=0.0, n_steps=n_steps, dt=dt, n_paths=n_paths,
                            scheme="euler", random_state=1)
    mean_exact = exact.log_residuals[-1, :].mean()
    mean_euler = euler.log_residuals[-1, :].mean()
    std_exact = exact.log_residuals[-1, :].std()
    assert abs(mean_exact - mean_euler) < 0.05 * max(std_exact, 1e-6) + 0.01
