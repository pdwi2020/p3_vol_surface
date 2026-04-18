from __future__ import annotations

import numpy as np
import pandas as pd

from p3.realized_vol import compute_jumps, har_rv_forecast, realized_bipower, realized_variance


def _intraday_frame(values_by_day: list[list[float]]) -> pd.DataFrame:
    timestamps = []
    returns = []
    start = pd.Timestamp("2024-01-02 09:30")
    for day_idx, day_values in enumerate(values_by_day):
        day_start = start + pd.Timedelta(days=day_idx)
        for step_idx, value in enumerate(day_values):
            timestamps.append(day_start + pd.Timedelta(minutes=5 * step_idx))
            returns.append(value)
    return pd.DataFrame({"timestamp": timestamps, "return": returns})


def _persistent_rv_series(n: int = 140, seed: int = 10) -> pd.Series:
    rng = np.random.default_rng(seed)
    values = np.full(n, 0.04, dtype=float)
    for idx in range(22, n - 1):
        daily = values[idx]
        weekly = values[idx - 4 : idx + 1].mean()
        monthly = values[idx - 21 : idx + 1].mean()
        values[idx + 1] = max(0.001, 0.02 + 0.45 * daily + 0.35 * weekly + 0.15 * monthly + rng.normal(0.0, 0.001))
    dates = pd.bdate_range("2022-01-03", periods=n)
    return pd.Series(values, index=dates)


def test_realized_variance_matches_sum_of_squares():
    frame = _intraday_frame([[0.01, -0.02, 0.03], [0.02, -0.01]])
    rv = realized_variance(frame)
    expected_day1 = 0.01**2 + 0.02**2 + 0.03**2
    expected_day2 = 0.02**2 + 0.01**2
    assert np.isclose(rv.iloc[0], expected_day1)
    assert np.isclose(rv.iloc[1], expected_day2)


def test_bipower_is_lower_than_rv_when_jumps_are_present():
    frame = _intraday_frame([[0.005, -0.004, 0.08, 0.003, -0.002]])
    rv = realized_variance(frame)
    bipower = realized_bipower(frame)
    assert bipower.iloc[0] < rv.iloc[0]


def test_har_rv_coefficients_sum_close_to_one_for_persistent_series():
    rv = _persistent_rv_series()
    forecast = har_rv_forecast(rv)
    coeffs = forecast.attrs["coefficients"]
    coefficient_sum = coeffs["beta_daily"] + coeffs["beta_weekly"] + coeffs["beta_monthly"]
    assert 0.8 < coefficient_sum < 1.1


def test_jump_test_flags_synthetic_jumps():
    frame = _intraday_frame([[0.004, -0.003, 0.09, 0.002, -0.001, 0.003]])
    jumps = compute_jumps(frame)
    assert jumps.iloc[0] > 1.96


def test_jump_statistic_is_small_without_jumps():
    frame = _intraday_frame([[0.004, -0.003, 0.002, 0.0015, -0.0025, 0.003]])
    jumps = compute_jumps(frame)
    assert abs(jumps.iloc[0]) < 1.96


def test_empty_inputs_are_handled_gracefully():
    empty = pd.DataFrame(columns=["timestamp", "return"])
    assert realized_variance(empty).empty
    assert realized_bipower(empty).empty
    assert har_rv_forecast(pd.Series(dtype=float)).empty
    assert compute_jumps(empty).empty
