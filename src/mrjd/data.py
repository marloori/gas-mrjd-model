"""
data.py
=======

Utilities for loading historical gas spot price data, and for generating a
*synthetic* sample dataset so that the whole project (calibration +
simulation) is runnable out of the box, without needing a proprietary GME
data subscription.

Getting real data
------------------
GME (Gestore dei Mercati Energetici) publishes historical MGAS / MGP-GAS
(PSV) prices and volumes on its market data / statistics portal
(https://www.mercatoelettrico.org, "GME Data" area) as downloadable
Excel/CSV files. There is no free public real-time API; registered market
participants and licensed data vendors (e.g. Refinitiv, ICIS, Platts/S&P
Global) provide programmatic feeds of the PSV / MGAS reference prices
(often called the "IGI" -- IG Index GME -- see GME's gas market FAQs).
To use this project with real data:

1. Download a daily PSV/MGAS price history as CSV (date, price columns).
2. Point :func:`load_price_series` at that file.

No real data is bundled with this repository (for licensing reasons); a
synthetic sample is provided instead (see :func:`generate_synthetic_gas_prices`
and ``data/sample_gas_prices.csv``) purely to demonstrate the calibration
and simulation workflow end-to-end.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .model import JumpParameters, MRJDModel, MRJDParameters, SeasonalParameters
from .simulate import simulate_paths


def load_price_series(
    csv_path: str | Path,
    date_col: str = "date",
    price_col: str = "price",
    date_format: str | None = None,
) -> pd.Series:
    """Load a historical daily gas spot price series from a CSV file.

    Parameters
    ----------
    csv_path : str or Path
        Path to a CSV file with at least a date column and a price column.
    date_col : str, default "date"
        Name of the column containing the trade/delivery date.
    price_col : str, default "price"
        Name of the column containing the spot price (EUR/MWh).
    date_format : str, optional
        Explicit strptime format for the date column (passed to
        ``pd.to_datetime``). Leave as None to let pandas infer it.

    Returns
    -------
    pd.Series
        Price series indexed by DatetimeIndex, sorted ascending, with
        duplicate dates removed (keeping the last) and named ``"price"``.
    """
    df = pd.read_csv(csv_path)
    if date_col not in df.columns or price_col not in df.columns:
        raise ValueError(
            f"CSV must contain columns '{date_col}' and '{price_col}'. "
            f"Found columns: {list(df.columns)}"
        )
    df[date_col] = pd.to_datetime(df[date_col], format=date_format)
    df = df.sort_values(date_col).drop_duplicates(subset=date_col, keep="last")
    series = pd.Series(
        df[price_col].astype(float).values,
        index=pd.DatetimeIndex(df[date_col]),
        name="price",
    )
    return series


def generate_synthetic_gas_prices(
    start_date: str = "2019-01-01",
    n_days: int = 365 * 6,
    seed: int = 42,
    mean_level_eur_mwh: float = 35.0,
    seasonal_amplitude: float = 0.20,
    kappa: float = 30.0,
    sigma: float = 0.55,
    jump_intensity: float = 8.0,
    jump_mean: float = 0.12,
    jump_std: float = 0.15,
) -> pd.Series:
    """Generate a synthetic-but-realistic daily gas price series by
    simulating the MRJD model itself, for demo/testing purposes when real
    GME MGAS data is not available.

    The defaults are loosely chosen to resemble pre-crisis-normalisation
    European gas price behaviour (moderate level, winter-peaking
    seasonality, occasional spikes) -- they are **illustrative only** and
    must not be used for actual risk/pricing decisions without proper
    calibration to real market data (see :mod:`mrjd.calibration`).

    Returns
    -------
    pd.Series
        Synthetic daily price series (EUR/MWh), indexed by DatetimeIndex.
    """
    seasonality = SeasonalParameters(
        level=float(np.log(mean_level_eur_mwh)),
        trend=0.0,
        cos_amplitude=seasonal_amplitude,
        sin_amplitude=0.0,
    )
    jumps = JumpParameters(intensity=jump_intensity, mean=jump_mean, std=jump_std)
    params = MRJDParameters(kappa=kappa, theta=0.0, sigma=sigma, jumps=jumps, seasonality=seasonality)
    model = MRJDModel(params)

    dt = 1.0 / 365.25
    result = simulate_paths(
        model, x0=0.0, n_steps=n_days, dt=dt, n_paths=1, scheme="exact", random_state=seed
    )
    dates = pd.date_range(start=start_date, periods=n_days + 1, freq="D")
    prices = result.prices[:, 0]
    return pd.Series(prices, index=dates, name="price")


def write_sample_csv(path: str | Path, **kwargs) -> Path:
    """Generate a synthetic sample series (see
    :func:`generate_synthetic_gas_prices`) and write it to ``path`` as a
    two-column CSV (``date``, ``price``). Returns the path written."""
    series = generate_synthetic_gas_prices(**kwargs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    series.rename_axis("date").reset_index().rename(columns={0: "price", "price": "price"}).to_csv(
        path, index=False
    )
    return path
