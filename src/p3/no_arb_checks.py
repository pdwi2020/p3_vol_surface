"""Analytic SVI density and finite-grid calendar diagnostics.

The density factor is Gatheral–Jacquier (2014), equation (2.1).
https://arxiv.org/abs/1204.0646
Finite-grid checks do not prove nonnegativity at every real log-strike.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from p3.svi_calibration import _coerce_params, svi_derivatives, svi_total_variance


def _grid(k_grid):
    grid = np.asarray(k_grid if k_grid is not None else np.linspace(-2, 2, 801), dtype=float)
    if grid.ndim != 1 or len(grid) < 3 or not np.isfinite(grid).all():
        raise ValueError("Use a finite one-dimensional grid of at least three points.")
    return np.unique(np.r_[grid, 0.0])


def butterfly_density(log_moneyness, params):
    """Gatheral's g(k); nonpositive or invalid total variance returns NaN."""
    k = np.asarray(log_moneyness, dtype=float)
    w = svi_total_variance(k, params)
    first, second = svi_derivatives(k, params)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        g = (1 - k * first / (2 * w))**2 - first**2 / 4 * (1 / w + 0.25) + second / 2
    return np.where((w > 0) & np.isfinite(w), g, np.nan)


def butterfly_check(params, *, forward: float, ttm: float, k_grid=None,
                    tolerance: float = -1e-8) -> dict:
    """Check analytic density, positive variance and admissible SVI wings."""
    if not np.isfinite(forward) or forward <= 0 or not np.isfinite(ttm) or ttm <= 0:
        raise ValueError("Forward and maturity must be positive and finite.")
    grid = _grid(k_grid)
    a, b, rho, _, sigma = _coerce_params(params)
    w = svi_total_variance(grid, params)
    g = butterfly_density(grid, params)
    invalid = ~np.isfinite(g) | (g < tolerance)
    min_variance = a + b * sigma * np.sqrt(max(1 - rho**2, 0))
    valid_params = (np.isfinite(_coerce_params(params)).all() and b >= 0
                    and sigma > 0 and abs(rho) < 1 and min_variance > 0)
    left_slope, right_slope = b * (1 - rho), b * (1 + rho)
    wings_pass = bool(0 <= left_slope < 2 and 0 <= right_slope < 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        d2 = -grid / np.sqrt(w) - np.sqrt(w) / 2
        density = g * np.exp(-d2**2 / 2) / (forward * np.exp(grid) * np.sqrt(2 * np.pi * w))
    return {
        "butterfly_pass": bool(valid_params and wings_pass and not invalid.any()),
        "minimum_g": float(np.min(g)) if np.isfinite(g).all() else float("nan"),
        "minimum_density_proxy": float(np.min(density)) if np.isfinite(density).all() else float("nan"),
        "minimum_total_variance": float(min_variance),
        "butterfly_violation_count": int(invalid.sum()),
        "checked_points": len(grid),
        "parameters_valid": bool(valid_params),
        "wing_slope_pass": wings_pass,
        "left_wing_slope": float(left_slope),
        "right_wing_slope": float(right_slope),
    }


def calendar_check(smiles_df: pd.DataFrame, *, k_grid=None,
                   tolerance: float = -1e-8) -> dict:
    """Check total variance across maturities, explicitly including ATM theta."""
    grid = _grid(k_grid)
    ordered = smiles_df.sort_values("ttm").reset_index(drop=True)
    if len(ordered) < 2:
        return {"calendar_pass": True, "minimum_calendar_spread": 0.0,
                "calendar_violation_count": 0, "theta_pass": True,
                "minimum_theta_spread": 0.0, "theta_violation_count": 0,
                "checked_pairs": 0}
    maturities = ordered["ttm"].to_numpy(dtype=float)
    if not np.isfinite(maturities).all() or np.any(maturities <= 0) or np.any(np.diff(maturities) <= 0):
        raise ValueError("Calendar checks require distinct positive maturities.")
    stack = np.vstack([svi_total_variance(grid, row) for _, row in ordered.iterrows()])
    diffs = np.diff(stack, axis=0)
    invalid = ~np.isfinite(diffs) | (diffs < tolerance) | (stack[:-1] <= 0) | (stack[1:] <= 0)
    theta = stack[:, np.flatnonzero(grid == 0)[0]]
    theta_diffs = np.diff(theta)
    theta_invalid = ~np.isfinite(theta_diffs) | (theta_diffs < tolerance) | (theta[:-1] <= 0) | (theta[1:] <= 0)
    return {
        "calendar_pass": bool(not invalid.any()),
        "minimum_calendar_spread": float(np.min(diffs)) if np.isfinite(diffs).all() else float("nan"),
        "calendar_violation_count": int(invalid.sum()),
        "theta_pass": bool(not theta_invalid.any()),
        "minimum_theta_spread": float(np.min(theta_diffs)) if np.isfinite(theta_diffs).all() else float("nan"),
        "theta_violation_count": int(theta_invalid.sum()),
        "checked_pairs": int(diffs.size),
    }
