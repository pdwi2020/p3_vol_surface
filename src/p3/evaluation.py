"""Evaluation helpers for P3 forecasts and variance proxy diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def surface_rmse(actual: pd.DataFrame, predicted: pd.DataFrame) -> float:
    aligned_actual, aligned_predicted = actual.align(predicted, join="inner", axis=0)
    if aligned_actual.empty:
        raise ValueError("No overlapping surfaces available for RMSE evaluation.")
    return float(np.sqrt(np.mean((aligned_actual.to_numpy(dtype=float) - aligned_predicted.to_numpy(dtype=float)) ** 2)))


def directional_accuracy(actual: pd.DataFrame, predicted: pd.DataFrame) -> float:
    actual_values = np.sign(actual.to_numpy(dtype=float))
    predicted_values = np.sign(predicted.to_numpy(dtype=float))
    mask = actual_values != 0
    if not mask.any():
        return 0.0
    return float(np.mean(actual_values[mask] == predicted_values[mask]))


def no_arb_pass_rates(smile_checks: pd.DataFrame, calendar_checks: pd.DataFrame) -> dict[str, float | int]:
    butterfly_rate = float(smile_checks["butterfly_pass"].mean()) if not smile_checks.empty else 0.0
    calendar_rate = float(calendar_checks["calendar_pass"].mean()) if not calendar_checks.empty else 0.0
    return {
        "butterfly_pass_rate": butterfly_rate,
        "calendar_pass_rate": calendar_rate,
        "overall_no_arb_rate": float(min(butterfly_rate, calendar_rate)),
        "butterfly_failed_smiles": int((~smile_checks["butterfly_pass"]).sum()) if not smile_checks.empty else 0,
        "calendar_failed_dates": int((~calendar_checks["calendar_pass"]).sum()) if not calendar_checks.empty else 0,
        "butterfly_violation_count": int(smile_checks.get("butterfly_violation_count", pd.Series(dtype=int)).sum()),
        "calendar_violation_count": int(calendar_checks.get("calendar_violation_count", pd.Series(dtype=int)).sum()),
        "theta_violation_count": int(calendar_checks.get("theta_violation_count", pd.Series(dtype=int)).sum()),
    }


def future_realized_variance(spot_series: pd.Series, window_days: int) -> pd.Series:
    log_returns = np.log(spot_series.astype(float)).diff()
    realized = pd.Series(index=spot_series.index, dtype=float)
    for idx in range(len(spot_series) - window_days):
        window = log_returns.iloc[idx + 1 : idx + 1 + window_days].dropna()
        if len(window) < window_days:
            continue
        realized.iloc[idx] = float(252.0 * np.mean(window.to_numpy(dtype=float) ** 2))
    return realized


def var_swap_pnl(
    *,
    predicted_surfaces: pd.DataFrame,
    actual_surfaces: pd.DataFrame,
    spot_series: pd.Series,
    forecast_horizon_days: int,
    tenor_days: int,
    surface_column: str,
) -> pd.DataFrame:
    target_dates = predicted_surfaces.index
    current_surfaces = actual_surfaces.shift(forecast_horizon_days).loc[target_dates]
    actual_future_surfaces = actual_surfaces.loc[target_dates]
    realized_var = future_realized_variance(spot_series.sort_index(), window_days=tenor_days).shift(forecast_horizon_days).loc[target_dates]

    implied_horizon = tenor_days / 365.0
    current_implied_var = current_surfaces[surface_column] / implied_horizon
    predicted_implied_var = predicted_surfaces[surface_column] / implied_horizon
    realized_var = realized_var.reindex(target_dates)

    signal = np.sign(predicted_implied_var - current_implied_var).replace({np.nan: 0.0})
    edge = realized_var - current_implied_var
    pnl = signal * edge

    actual_surface_var = actual_future_surfaces[surface_column] / implied_horizon
    output = pd.DataFrame(
        {
            "target_date": target_dates,
            "current_implied_var": current_implied_var.to_numpy(dtype=float),
            "predicted_implied_var": predicted_implied_var.to_numpy(dtype=float),
            "actual_future_implied_var": actual_surface_var.to_numpy(dtype=float),
            "realized_variance": realized_var.to_numpy(dtype=float),
            "signal": signal.to_numpy(dtype=float),
            "edge": edge.to_numpy(dtype=float),
            "pnl": pnl.to_numpy(dtype=float),
        },
        index=target_dates,
    )
    output["cumulative_pnl"] = output["pnl"].fillna(0.0).cumsum()
    return output.dropna(subset=["realized_variance"]).copy()
