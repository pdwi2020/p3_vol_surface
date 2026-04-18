"""Realized-volatility estimators and HAR-RV forecasting helpers."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.special import gamma


def _return_series(intraday_returns: pd.DataFrame) -> pd.Series:
    if not isinstance(intraday_returns, pd.DataFrame):
        raise TypeError("intraday_returns must be a pandas DataFrame.")
    if intraday_returns.empty:
        return pd.Series(dtype=float)
    if isinstance(intraday_returns.index, pd.DatetimeIndex):
        index = pd.to_datetime(intraday_returns.index).tz_localize(None)
        data = intraday_returns.select_dtypes(include=["number"])
        if data.empty:
            raise ValueError("intraday_returns must contain at least one numeric column.")
        column = "return" if "return" in data.columns else data.columns[0]
        return pd.Series(data[column].to_numpy(dtype=float), index=index)
    if "timestamp" not in intraday_returns.columns:
        raise ValueError("intraday_returns must have a DatetimeIndex or a 'timestamp' column.")
    data = intraday_returns.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"]).dt.tz_localize(None)
    numeric = data.select_dtypes(include=["number"])
    if numeric.empty:
        raise ValueError("intraday_returns must contain at least one numeric column.")
    column = "return" if "return" in numeric.columns else numeric.columns[0]
    return pd.Series(pd.to_numeric(data[column], errors="coerce").to_numpy(dtype=float), index=data["timestamp"])


def realized_variance(intraday_returns: pd.DataFrame, freq: str = "5min") -> pd.Series:
    """RV_t = Σ_i r_{i,t}² aggregated to the calendar day."""

    series = _return_series(intraday_returns).dropna()
    if series.empty:
        return pd.Series(dtype=float, name="realized_variance")
    return series.pow(2).groupby(series.index.normalize()).sum().rename("realized_variance")


def realized_bipower(intraday_returns: pd.DataFrame, freq: str = "5min") -> pd.Series:
    """Barndorff-Nielsen-Shephard bipower variation."""

    series = _return_series(intraday_returns).dropna()
    if series.empty:
        return pd.Series(dtype=float, name="realized_bipower")
    mu1 = math.sqrt(2.0 / math.pi)
    rows: list[tuple[pd.Timestamp, float]] = []
    for day, values in series.groupby(series.index.normalize()):
        arr = values.to_numpy(dtype=float)
        if arr.size < 2:
            rows.append((pd.Timestamp(day), 0.0))
            continue
        bipower = np.sum(np.abs(arr[1:]) * np.abs(arr[:-1])) / (mu1**2)
        rows.append((pd.Timestamp(day), float(bipower)))
    return pd.Series(dict(rows), name="realized_bipower").sort_index()


def _har_design(rv_series: pd.Series, daily: int, weekly: int, monthly: int) -> tuple[pd.DataFrame, pd.Series]:
    rv = pd.to_numeric(rv_series, errors="coerce").dropna().astype(float).sort_index()
    X = pd.DataFrame(
        {
            "rv_daily": rv.rolling(daily).mean(),
            "rv_weekly": rv.rolling(weekly).mean(),
            "rv_monthly": rv.rolling(monthly).mean(),
        },
        index=rv.index,
    )
    y = rv.shift(-1).rename("target")
    valid = X.join(y).dropna()
    return valid[["rv_daily", "rv_weekly", "rv_monthly"]], valid["target"]


def har_rv_forecast(rv_series: pd.Series, daily: int = 1, weekly: int = 5, monthly: int = 22) -> pd.Series:
    """Fit the HAR-RV model by OLS and return one-step-ahead fitted forecasts."""

    if not isinstance(rv_series, pd.Series):
        raise TypeError("rv_series must be a pandas Series.")
    if rv_series.dropna().empty:
        return pd.Series(dtype=float, name="har_rv_forecast")
    X, y = _har_design(rv_series, daily, weekly, monthly)
    if X.empty:
        return pd.Series(dtype=float, name="har_rv_forecast")
    design = np.column_stack([np.ones(len(X)), X.to_numpy(dtype=float)])
    coeffs, *_ = np.linalg.lstsq(design, y.to_numpy(dtype=float), rcond=None)
    predictions = design @ coeffs
    output = pd.Series(predictions, index=y.index, name="har_rv_forecast")
    output.attrs["coefficients"] = {
        "intercept": float(coeffs[0]),
        "beta_daily": float(coeffs[1]),
        "beta_weekly": float(coeffs[2]),
        "beta_monthly": float(coeffs[3]),
    }
    return output


def compute_jumps(intraday_returns: pd.DataFrame) -> pd.Series:
    """Compute the BNS jump z-statistic on each trading day."""

    series = _return_series(intraday_returns).dropna()
    if series.empty:
        return pd.Series(dtype=float, name="jump_zscore")
    mu_43 = float(2.0 ** (2.0 / 3.0) * gamma(7.0 / 6.0) / math.sqrt(math.pi))
    jump_constant = (math.pi / 2.0) ** 2 + math.pi - 5.0
    rows: list[tuple[pd.Timestamp, float]] = []
    for day, values in series.groupby(series.index.normalize()):
        arr = values.to_numpy(dtype=float)
        n = arr.size
        if n < 3:
            rows.append((pd.Timestamp(day), np.nan))
            continue
        rv = float(np.sum(arr**2))
        bv = float(np.sum(np.abs(arr[1:]) * np.abs(arr[:-1])) / (math.sqrt(2.0 / math.pi) ** 2))
        tripower = float(
            (n / max(n - 2, 1))
            * mu_43 ** (-3)
            * np.sum(np.abs(arr[2:]) ** (4.0 / 3.0) * np.abs(arr[1:-1]) ** (4.0 / 3.0) * np.abs(arr[:-2]) ** (4.0 / 3.0))
        )
        if rv <= 0 or bv <= 0:
            rows.append((pd.Timestamp(day), np.nan))
            continue
        scale = jump_constant * max(1.0, tripower / max(bv**2, 1e-12)) / n
        zscore = ((rv - bv) / rv) / math.sqrt(max(scale, 1e-12))
        rows.append((pd.Timestamp(day), float(zscore)))
    return pd.Series(dict(rows), name="jump_zscore").sort_index()
