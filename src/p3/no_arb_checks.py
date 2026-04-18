"""Numerical no-arbitrage checks for calibrated smiles."""

from __future__ import annotations

import numpy as np
import pandas as pd

from p3.svi_calibration import black_scholes_price, svi_total_variance


def butterfly_check(
    params: dict[str, float] | pd.Series,
    *,
    forward: float,
    ttm: float,
    k_grid: np.ndarray | None = None,
    tolerance: float = -1e-5,
) -> dict[str, float | bool]:
    """Check convexity of call prices on a dense strike grid."""

    grid = np.asarray(k_grid if k_grid is not None else np.linspace(-0.35, 0.35, 81), dtype=float)
    total_variance = np.maximum(svi_total_variance(grid, params), 1e-8)
    strikes = np.maximum(forward * np.exp(grid), 1e-8)
    vols = np.sqrt(total_variance / max(ttm, 1e-8))
    call_prices = black_scholes_price(forward=forward, strike=strikes, ttm=ttm, vol=vols, option_type="call")
    first_derivative = np.gradient(call_prices, strikes)
    second_derivative = np.gradient(first_derivative, strikes)
    minimum_density_proxy = float(np.min(second_derivative))
    return {
        "butterfly_pass": bool(minimum_density_proxy >= tolerance),
        "minimum_density_proxy": minimum_density_proxy,
    }


def calendar_check(
    smiles_df: pd.DataFrame,
    *,
    k_grid: np.ndarray | None = None,
    tolerance: float = -1e-5,
) -> dict[str, float | bool]:
    """Check monotonicity of total variance across maturities."""

    grid = np.asarray(k_grid if k_grid is not None else np.linspace(-0.35, 0.35, 41), dtype=float)
    ordered = smiles_df.sort_values("ttm").reset_index(drop=True)
    if len(ordered) < 2:
        return {"calendar_pass": True, "minimum_calendar_spread": 0.0}

    total_variance_stack = np.vstack([svi_total_variance(grid, row) for _, row in ordered.iterrows()])
    diffs = np.diff(total_variance_stack, axis=0)
    minimum_calendar_spread = float(np.min(diffs))
    return {
        "calendar_pass": bool(minimum_calendar_spread >= tolerance),
        "minimum_calendar_spread": minimum_calendar_spread,
    }
