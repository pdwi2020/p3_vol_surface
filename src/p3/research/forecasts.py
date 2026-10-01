"""Causal expanding-window forecasts in daily-variance units."""

from __future__ import annotations

import numpy as np
import pandas as pd

from p3.garch import GARCH11
from p3.research.alignment import finite_values, future_mean, require_sessions

MODELS = ("HAR-RV", "HARQ", "HAR+VIX", "HAR+SPY-IV30")
FORECAST_FLOOR = 1e-12
# A single incomplete minute session would otherwise void every lag average
# containing it, costing 22 consecutive origins for one missing day.
WEEKLY_WINDOW, WEEKLY_MIN_PERIODS = 5, 4
MONTHLY_WINDOW, MONTHLY_MIN_PERIODS = 22, 20


def har_features(
    rv: pd.Series,
    model: str = "HAR-RV",
    *,
    rq: pd.Series | None = None,
    vix: pd.Series | None = None,
    spy_iv30: pd.Series | None = None,
) -> pd.DataFrame:
    """Build end-of-session HAR predictors; missing sessions stay missing."""
    require_sessions(rv.index)
    if model not in MODELS:
        raise ValueError(f"Unknown regression model: {model}")
    values = finite_values(rv, nonnegative=True)
    result = pd.DataFrame({
        "rv_daily": values,
        "rv_weekly": values.rolling(WEEKLY_WINDOW, min_periods=WEEKLY_MIN_PERIODS).mean(),
        "rv_monthly": values.rolling(MONTHLY_WINDOW, min_periods=MONTHLY_MIN_PERIODS).mean(),
    })
    extra = {"HARQ": rq, "HAR+VIX": vix, "HAR+SPY-IV30": spy_iv30}.get(model)
    if model != "HAR-RV":
        if extra is None or not extra.index.equals(rv.index):
            raise ValueError(f"{model} requires a predictor on the identical session index.")
        extra = finite_values(extra, nonnegative=True)
        if model == "HARQ":
            result["rq_interaction"] = values * np.sqrt(extra)
        elif model == "HAR+VIX":
            result["vix_daily_variance"] = (extra.where(extra > 0) / 100.0) ** 2 / 252.0
        else:
            result["spy_daily_variance"] = extra.where(extra > 0) / 252.0
    return result


def _origins(index: pd.DatetimeIndex, start: str, origins: pd.DatetimeIndex | None) -> np.ndarray:
    if origins is None:
        return np.flatnonzero(index >= pd.Timestamp(start))
    if not origins.is_unique or not origins.is_monotonic_increasing or not origins.isin(index).all():
        raise ValueError("origins must be unique, increasing dates contained in the session index.")
    return index.get_indexer(origins[origins >= pd.Timestamp(start)])


def _insanity_filter(prediction: float, labels: np.ndarray) -> tuple[float, bool]:
    """Bollerslev, Patton and Quaedvlieg (2016): replace an out-of-range
    forecast with the training-sample mean rather than letting it stand.

    Unconstrained HARQ and HAR+VIX regressions can fit a negative variance.
    Flooring such a forecast at 1e-12 leaves QLIKE dominated by a handful of
    origins, so this secondary specification truncates to the observed
    training range instead. It never sees a label beyond its origin.
    """
    if not len(labels) or not np.isfinite(prediction):
        return np.nan, False
    low, high = float(labels.min()), float(labels.max())
    if low <= prediction <= high:
        return float(prediction), False
    return float(labels.mean()), True


def _scaled_ols(x: np.ndarray, y: np.ndarray, current: np.ndarray) -> tuple[float, int]:
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1.0
    design = np.column_stack([np.ones(len(x)), (x - center) / scale])
    coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    prediction = np.r_[1.0, (current - center) / scale] @ coefficients
    return float(prediction), int(rank)


def regression_forecasts(
    rv: pd.Series,
    horizon: int,
    model: str = "HAR-RV",
    *,
    rq: pd.Series | None = None,
    vix: pd.Series | None = None,
    spy_iv30: pd.Series | None = None,
    start: str = "2010-01-01",
    min_training: int = 252,
    origins: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Fit only labels maturing by each origin, irrespective of future targets."""
    if min_training < 1:
        raise ValueError("min_training must be positive.")
    target = future_mean(rv, horizon)
    features = har_features(rv, model, rq=rq, vix=vix, spy_iv30=spy_iv30)
    x, y = features.to_numpy(), target.to_numpy()
    complete = np.isfinite(x).all(axis=1) & np.isfinite(y)
    rows = []
    for position in _origins(rv.index, start, origins):
        training = np.flatnonzero(complete[: max(0, position - horizon + 1)])
        row = {
            "date": rv.index[position],
            "model": model,
            "horizon": horizon,
            "actual": y[position],
            "forecast": np.nan,
            "forecast_filtered": np.nan,
            "raw_forecast": np.nan,
            "floored": False,
            "insanity_filtered": False,
            "training_n": len(training),
            "fit_rank": 0,
            "last_training_origin": pd.NaT,
            "last_label_session": pd.NaT,
            "status": "insufficient_training",
        }
        if len(training):
            row["last_training_origin"] = rv.index[training[-1]]
            row["last_label_session"] = rv.index[training[-1] + horizon]
        if not np.isfinite(x[position]).all():
            row["status"] = "missing_predictors"
        elif len(training) >= min_training:
            try:
                prediction, rank = _scaled_ols(x[training], y[training], x[position])
                row["fit_rank"] = rank
                if np.isfinite(prediction):
                    filtered, truncated = _insanity_filter(prediction, y[training])
                    row.update(
                        forecast=max(FORECAST_FLOOR, prediction),
                        forecast_filtered=max(FORECAST_FLOOR, filtered),
                        raw_forecast=prediction,
                        floored=prediction < FORECAST_FLOOR,
                        insanity_filtered=truncated,
                        status="ok",
                    )
                else:
                    row["status"] = "nonfinite_fit"
            except np.linalg.LinAlgError:
                row["status"] = "fit_failed"
        rows.append(row)
    return pd.DataFrame(
        rows,
        columns=[
            "date",
            "model",
            "horizon",
            "actual",
            "forecast",
            "forecast_filtered",
            "raw_forecast",
            "floored",
            "insanity_filtered",
            "training_n",
            "fit_rank",
            "last_training_origin",
            "last_label_session",
            "status",
        ],
    )


def garch_forecasts(
    returns: pd.Series,
    rv: pd.Series,
    horizons: tuple[int, ...] = (1, 5, 22),
    *,
    start: str = "2010-01-01",
    min_training: int = 252,
    origins: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Fit once per origin on its contiguous return history; never annualize."""
    require_sessions(rv.index)
    if not returns.index.equals(rv.index):
        raise ValueError("returns and rv must have the identical session index.")
    if min_training < 20:
        raise ValueError("GARCH requires min_training >= 20.")
    if not horizons or len(set(horizons)) != len(horizons):
        raise ValueError("horizons must be nonempty and unique.")
    targets = {h: future_mean(rv, h) for h in horizons}
    values = finite_values(returns)
    rows = []
    for position in _origins(rv.index, start, origins):
        prefix = values.iloc[: position + 1]
        missing = np.flatnonzero(prefix.isna())
        first = int(missing[-1] + 1) if len(missing) else 0
        training = prefix.iloc[first:]
        status, path, fit_message = "insufficient_training", None, None
        if len(training) >= min_training:
            try:
                fitted = GARCH11().fit(training)
                fit_message = getattr(fitted, "fit_message_", None)
                status = "fit_failed"
                if fitted.fit_success_:
                    path = fitted.forecast(max(horizons))
                    status = "ok" if np.isfinite(path).all() and (path > 0).all() else "nonfinite_fit"
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
                status = "fit_failed"
                fit_message = type(error).__name__
        for horizon in horizons:
            raw = float(path[:horizon].mean()) if status == "ok" else np.nan
            rows.append(
                {
                    "date": rv.index[position],
                    "model": "GARCH",
                    "horizon": horizon,
                    "actual": targets[horizon].iloc[position],
                    "forecast": max(raw, FORECAST_FLOOR) if np.isfinite(raw) else np.nan,
                    "forecast_filtered": max(raw, FORECAST_FLOOR) if np.isfinite(raw) else np.nan,
                    "raw_forecast": raw,
                    "floored": bool(raw < FORECAST_FLOOR),
                    "insanity_filtered": False,
                    "training_n": len(training),
                    "training_start": training.index[0] if len(training) else pd.NaT,
                    "status": status,
                    "fit_message": fit_message,
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "date",
            "model",
            "horizon",
            "actual",
            "forecast",
            "forecast_filtered",
            "raw_forecast",
            "floored",
            "insanity_filtered",
            "training_n",
            "training_start",
            "status",
            "fit_message",
        ],
    )
