from __future__ import annotations

import numpy as np
import pandas as pd

from p3.evaluation import directional_accuracy, surface_rmse, var_swap_pnl
from p3.forecaster import AR1Forecaster, HARForecaster, MLPForecaster


def _factor_moves() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-02", periods=55)
    data = np.zeros((len(dates), 3))
    for idx in range(1, len(dates)):
        data[idx, 0] = 0.8 * data[idx - 1, 0] + rng.normal(0, 0.05)
        data[idx, 1] = 0.6 * data[idx - 1, 1] + rng.normal(0, 0.04)
        data[idx, 2] = 0.5 * data[idx - 1, 2] + rng.normal(0, 0.03)
    return pd.DataFrame(data, index=dates, columns=["PC1", "PC2", "PC3"])


def test_forecaster_interfaces():
    factor_moves = _factor_moves()
    models = [
        AR1Forecaster(horizon_days=1),
        HARForecaster(horizon_days=1),
        MLPForecaster(horizon_days=1, lookback_days=10, hidden_layer_sizes=(8,), max_iter=400, random_state=7),
    ]
    for model in models:
        dataset = model.build_design(factor_moves)
        split = int(len(dataset.X) * 0.7)
        X_train, y_train = dataset.X.iloc[:split], dataset.y.iloc[:split]
        X_test = dataset.X.iloc[split:]
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        assert preds.shape == dataset.y.iloc[split:].shape


def test_surface_rmse_directional_accuracy_and_varswap():
    dates = pd.bdate_range("2024-01-02", periods=40)
    actual = pd.DataFrame({"tenor_021_k_+0.000": np.linspace(0.03, 0.05, len(dates))}, index=dates)
    predicted = actual + 0.001
    assert surface_rmse(actual, predicted) > 0
    moves_actual = pd.DataFrame({"PC1": [1.0, -1.0, 1.0], "PC2": [-1.0, -1.0, 1.0]})
    moves_pred = pd.DataFrame({"PC1": [2.0, -0.5, -1.0], "PC2": [-2.0, -1.0, 0.5]})
    assert 0.0 <= directional_accuracy(moves_actual, moves_pred) <= 1.0

    spot = pd.Series(np.linspace(500.0, 520.0, len(dates)), index=dates)
    pnl = var_swap_pnl(
        predicted_surfaces=predicted.iloc[5:25],
        actual_surfaces=actual,
        spot_series=spot,
        forecast_horizon_days=1,
        tenor_days=5,
        surface_column="tenor_021_k_+0.000",
    )
    assert not pnl.empty
    assert {"signal", "pnl", "cumulative_pnl"}.issubset(pnl.columns)
