"""
utils.py
========

Small, dependency-light helper functions shared across the package.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def to_year_fraction(index: pd.DatetimeIndex, origin: pd.Timestamp | None = None) -> np.ndarray:
    """Convert a DatetimeIndex into fractional years since ``origin``
    (default: the first timestamp in the index).

    Uses a fixed 365.25-day year, which is precise enough for calibration
    and simulation purposes (sub-permille effect on annualised parameters).

    Parameters
    ----------
    index : pd.DatetimeIndex
    origin : pd.Timestamp, optional
        Reference "t=0" date. Defaults to ``index[0]``.

    Returns
    -------
    np.ndarray of float, shape (len(index),)
    """
    if origin is None:
        origin = index[0]
    delta_days = (index - origin).total_seconds() / 86400.0
    return np.asarray(delta_days) / 365.25


def date_to_year_fraction(date: pd.Timestamp, origin: pd.Timestamp) -> float:
    """Fractional-year offset of a single ``date`` relative to ``origin``.
    Convenience for lining up a simulation's ``t0`` with a historical
    calibration's time origin, e.g.::

        t0 = date_to_year_fraction(pd.Timestamp("2026-08-03"), calibration_origin)
    """
    return float((pd.Timestamp(date) - pd.Timestamp(origin)).total_seconds() / 86400.0 / 365.25)


def annualisation_factor(dt_days: float) -> float:
    """Convert a per-step time increment in **days** to **years**
    (dividing by 365.25), the convention used throughout this package for
    ``dt`` arguments to :func:`mrjd.simulate.simulate_paths`."""
    return dt_days / 365.25


def set_global_seed(seed: int) -> np.random.Generator:
    """Create (and return) a numpy random Generator seeded with ``seed``.
    Prefer passing this Generator explicitly to functions that accept a
    ``random_state`` argument, rather than relying on global RNG state."""
    return np.random.default_rng(seed)
