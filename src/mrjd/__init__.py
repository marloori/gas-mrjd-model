"""
mrjd -- Mean-Reverting Jump-Diffusion model for Italian gas spot prices
========================================================================

A small, thoroughly documented library for simulating and calibrating a
mean-reverting jump-diffusion (MRJD) model of natural gas spot prices, as
traded on GME's Italian gas spot market (MGAS / MGP-GAS, PSV virtual
trading point) -- the sister market to the Italian Power Exchange (IPEX),
both operated by GME (Gestore dei Mercati Energetici).

Quick start
-----------
>>> from mrjd import MRJDModel, MRJDParameters, simulate_paths
>>> params = MRJDParameters()  # sensible illustrative defaults
>>> model = MRJDModel(params)
>>> result = simulate_paths(model, x0=0.0, n_steps=252, dt=1/365.25, n_paths=500, random_state=0)
>>> result.prices.shape
(253, 500)

See the ``examples/`` and ``README.md`` in the project root for full
calibration + simulation walkthroughs.
"""

from .model import (
    JumpParameters,
    MRJDModel,
    MRJDParameters,
    SeasonalParameters,
)
from .simulate import SimulationResult, simulate_paths, simulate_single_path
from .calibration import (
    ReversionJumpFitResult,
    SeasonalFitResult,
    calibrate,
    fit_jumps_and_reversion,
    fit_seasonality,
)
from .data import generate_synthetic_gas_prices, load_price_series, write_sample_csv

__all__ = [
    "JumpParameters",
    "MRJDModel",
    "MRJDParameters",
    "SeasonalParameters",
    "SimulationResult",
    "simulate_paths",
    "simulate_single_path",
    "ReversionJumpFitResult",
    "SeasonalFitResult",
    "calibrate",
    "fit_jumps_and_reversion",
    "fit_seasonality",
    "generate_synthetic_gas_prices",
    "load_price_series",
    "write_sample_csv",
]

__version__ = "0.1.0"
