from __future__ import annotations

import numpy as np
import pandas as pd

from p3.forecast_horserace import (
    daily_rv_proxy_from_spot,
    garch_h_step,
    har_rv_h_step,
    mse_loss,
    qlike_loss,
    summarize_horserace,
    walk_forward_horserace,
)


def _spot_series(n: int = 100) -> pd.Series:
    rng = np.random.default_rng(seed=42)
    returns = rng.normal(0.0005, 0.01, size=n)
    spot = 100.0 * np.exp(np.cumsum(returns))
    return pd.Series(spot, index=pd.bdate_range("2024-01-02", periods=n))


def _simulate_garch(n: int = 260, omega: float = 0.01, alpha: float = 0.05, beta: float = 0.92) -> pd.Series:
    rng = np.random.default_rng(seed=42)
    h = np.empty(n, dtype=float)
    eps = np.empty(n, dtype=float)
    h[0] = omega / (1.0 - alpha - beta)
    eps[0] = rng.normal(0.0, np.sqrt(h[0]))
    for idx in range(1, n):
        h[idx] = omega + alpha * eps[idx - 1] ** 2 + beta * h[idx - 1]
        eps[idx] = rng.normal(0.0, np.sqrt(h[idx]))
    eps[-15:] *= 0.05
    return pd.Series(eps, index=pd.bdate_range("2023-01-02", periods=n))


def test_qlike_loss_is_correct_on_known_values():
    assert qlike_loss(np.array([1.0]), np.array([1.0])) == 0.0
    assert qlike_loss(np.array([2.0]), np.array([1.0])) == 1.0


def test_mse_loss_is_correct_on_known_values():
    assert mse_loss(np.array([1.0, 3.0]), np.array([1.0, 1.0])) == 2.0


def test_daily_rv_proxy_shape():
    rv = daily_rv_proxy_from_spot(_spot_series())
    assert len(rv) == 99
    assert (rv > 0.0).all()


def test_har_rv_h_step_returns_finite_for_synthetic_persistent_rv():
    rng = np.random.default_rng(seed=42)
    values = np.full(140, 0.04, dtype=float)
    for idx in range(1, len(values)):
        values[idx] = max(0.001, 0.004 + 0.9 * values[idx - 1] + rng.normal(0.0, 0.001))
    rv = pd.Series(values, index=pd.bdate_range("2022-01-03", periods=len(values)))
    forecast, coeffs = har_rv_h_step(rv, h=5)
    assert np.isfinite(forecast)
    assert set(coeffs) == {"intercept", "beta_daily", "beta_weekly", "beta_monthly"}


def test_garch_h_step_iterates_persistence_correctly():
    one_step, _ = garch_h_step(_simulate_garch(), h=1)
    five_step, _ = garch_h_step(_simulate_garch(), h=5)
    assert np.isfinite(one_step)
    assert np.isfinite(five_step)
    assert five_step > one_step


def test_walk_forward_horserace_smoke():
    spot = _spot_series()
    returns = np.log(spot).diff().dropna()
    panel = walk_forward_horserace(daily_rv_proxy_from_spot(spot), returns, horizons=(1, 5), initial_window=30)
    counts = panel.groupby(["horizon", "model"]).size()
    assert set(panel.columns) == {"date", "horizon", "model", "forecast", "actual"}
    assert counts.loc[(1, "HAR")] > 0 and counts.loc[(1, "GARCH")] > 0
    assert counts.loc[(5, "HAR")] > 0 and counts.loc[(5, "GARCH")] > 0


def test_summarize_returns_per_model_per_horizon_metrics():
    panel = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02"] * 4),
            "horizon": [1, 1, 5, 5],
            "model": ["HAR", "GARCH", "HAR", "GARCH"],
            "forecast": [0.8, 1.1, 1.4, 1.5],
            "actual": [1.0, 1.0, 1.2, 1.2],
        }
    )
    summary = summarize_horserace(panel)
    assert set(summary) == {"1", "5"}
    assert set(summary["1"]) == {"GARCH", "HAR"}
    assert summary["5"]["HAR"]["n_observations"] == 1
    assert summary["1"]["GARCH"]["mse"] > 0.0
