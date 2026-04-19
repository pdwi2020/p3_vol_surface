"""Walk-forward realized-volatility forecast horserace utilities.

References: Fulvio Corsi (2009), "A Simple Approximate Long-Memory Model of
Realized Volatility"; Tim Bollerslev (1986), "Generalized autoregressive
conditional heteroskedasticity"; Andrew Patton (2011), "Volatility forecast
comparison using imperfect volatility proxies."
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from p3.garch import GARCH11
from p3.realized_vol import _har_design

_EPS = 1e-12


def daily_rv_proxy_from_spot(spot_series: pd.Series) -> pd.Series:
    """Return an annualized daily realized-variance proxy from squared log returns."""

    if not isinstance(spot_series, pd.Series):
        raise TypeError("spot_series must be a pandas Series.")
    spot = pd.to_numeric(spot_series, errors="coerce").dropna().astype(float).sort_index()
    if spot.empty:
        return pd.Series(dtype=float, name="daily_rv_proxy")
    log_returns = np.log(spot).diff().dropna()
    return (252.0 * log_returns.pow(2)).rename("daily_rv_proxy")


def _coerce_loss_inputs(actual: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    actual_arr = np.asarray(actual, dtype=float)
    predicted_arr = np.asarray(predicted, dtype=float)
    if actual_arr.shape != predicted_arr.shape:
        raise ValueError("actual and predicted must have the same shape.")
    mask = np.isfinite(actual_arr) & np.isfinite(predicted_arr)
    if not mask.any():
        raise ValueError("actual and predicted must contain at least one finite pair.")
    return actual_arr[mask], predicted_arr[mask]


def qlike_loss(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Return QLIKE = mean(log(predicted) + actual / predicted - 1)."""

    actual_arr, predicted_arr = _coerce_loss_inputs(actual, predicted)
    actual_arr = np.clip(actual_arr, 0.0, None)
    predicted_arr = np.clip(predicted_arr, _EPS, None)
    return float(np.mean(np.log(predicted_arr) + actual_arr / predicted_arr - 1.0))


def mse_loss(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Return mean-squared error."""

    actual_arr, predicted_arr = _coerce_loss_inputs(actual, predicted)
    return float(np.mean((actual_arr - predicted_arr) ** 2))


def _future_average_target(rv: pd.Series, h: int) -> pd.Series:
    target = pd.Series(np.nan, index=rv.index, name="target", dtype=float)
    values = rv.to_numpy(dtype=float)
    for idx in range(len(rv) - h):
        target.iloc[idx] = float(values[idx + 1 : idx + 1 + h].mean())
    return target


def har_rv_h_step(
    rv_series: pd.Series,
    h: int,
    daily: int = 1,
    weekly: int = 5,
    monthly: int = 22,
) -> tuple[float, dict]:
    """Fit HAR-RV and return the next h-step mean-RV forecast and coefficients."""

    if h <= 0:
        raise ValueError("h must be positive.")
    rv = pd.to_numeric(rv_series, errors="coerce").dropna().astype(float).sort_index()
    if rv.empty:
        raise ValueError("rv_series must contain at least one finite observation.")
    if h == 1:
        X, y = _har_design(rv, daily, weekly, monthly)
    else:
        features = pd.DataFrame(
            {
                "rv_daily": rv.rolling(daily).mean(),
                "rv_weekly": rv.rolling(weekly).mean(),
                "rv_monthly": rv.rolling(monthly).mean(),
            },
            index=rv.index,
        )
        valid = features.join(_future_average_target(rv, h)).dropna()
        X, y = valid[["rv_daily", "rv_weekly", "rv_monthly"]], valid["target"]
    if X.empty:
        raise ValueError("Not enough observations to fit HAR-RV.")
    design = np.column_stack([np.ones(len(X)), X.to_numpy(dtype=float)])
    coeffs, *_ = np.linalg.lstsq(design, y.to_numpy(dtype=float), rcond=None)
    latest = np.array(
        [
            1.0,
            float(rv.iloc[-daily:].mean()),
            float(rv.iloc[-weekly:].mean()),
            float(rv.iloc[-monthly:].mean()),
        ],
        dtype=float,
    )
    forecast = float(np.clip(latest @ coeffs, _EPS, None))
    return forecast, {
        "intercept": float(coeffs[0]),
        "beta_daily": float(coeffs[1]),
        "beta_weekly": float(coeffs[2]),
        "beta_monthly": float(coeffs[3]),
    }


def garch_h_step(returns: pd.Series, h: int) -> tuple[float, dict]:
    """Fit GARCH(1,1) and return the annualized mean variance forecast over h days."""

    if h <= 0:
        raise ValueError("h must be positive.")
    model = GARCH11().fit(returns)
    params = model.params()
    persistence = float(params["alpha"] + params["beta"])
    sigma_t = float(model.conditional_variance_[-1])
    path = []
    for step in range(1, h + 1):
        geom_sum = step if abs(1.0 - persistence) < _EPS else (1.0 - persistence**step) / (1.0 - persistence)
        path.append(float(params["omega"] * geom_sum + (persistence**step) * sigma_t))
    annualized = 252.0 * np.asarray(path, dtype=float)
    long_run = params["omega"] / max(1.0 - persistence, _EPS)
    return float(annualized.mean()), {
        **params,
        "persistence": persistence,
        "current_variance": float(252.0 * sigma_t),
        "long_run_variance": float(252.0 * long_run),
        "forecast_path": annualized.tolist(),
    }


def walk_forward_horserace(
    rv_series: pd.Series,
    returns: pd.Series,
    horizons: tuple[int, ...] = (1, 5, 22),
    initial_window: int = 60,
) -> pd.DataFrame:
    """Run a walk-forward HAR-RV vs GARCH horserace and return a long panel."""

    if initial_window <= 0:
        raise ValueError("initial_window must be positive.")
    data = pd.concat(
        [pd.to_numeric(rv_series, errors="coerce"), pd.to_numeric(returns, errors="coerce")],
        axis=1,
        keys=["rv", "returns"],
    ).dropna().sort_index()
    rows: list[dict[str, float | int | pd.Timestamp | str]] = []
    for end_idx in range(initial_window - 1, len(data)):
        for h in horizons:
            if h <= 0 or end_idx + h >= len(data):
                continue
            train = data.iloc[: end_idx + 1]
            actual = float(data["rv"].iloc[end_idx + 1 : end_idx + 1 + h].mean())
            for model_name, func, series_name in (
                ("HAR", har_rv_h_step, "rv"),
                ("GARCH", garch_h_step, "returns"),
            ):
                try:
                    forecast, _ = func(train[series_name], h)
                except ValueError:
                    continue
                rows.append(
                    {
                        "date": data.index[end_idx],
                        "horizon": int(h),
                        "model": model_name,
                        "forecast": float(forecast),
                        "actual": actual,
                    }
                )
    return pd.DataFrame(rows, columns=["date", "horizon", "model", "forecast", "actual"])


def summarize_horserace(panel: pd.DataFrame) -> dict:
    """Return nested horizon -> model metrics for a forecast horserace panel."""

    summary: dict[str, dict[str, dict[str, float | int]]] = {}
    if panel.empty:
        return summary
    for (horizon, model), group in panel.groupby(["horizon", "model"], sort=True):
        summary.setdefault(str(int(horizon)), {})[str(model)] = {
            "mse": mse_loss(group["actual"].to_numpy(), group["forecast"].to_numpy()),
            "qlike": qlike_loss(group["actual"].to_numpy(), group["forecast"].to_numpy()),
            "n_observations": int(len(group)),
        }
    return summary
