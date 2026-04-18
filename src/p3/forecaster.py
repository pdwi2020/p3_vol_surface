"""Forecasting baselines for surface factor moves."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


@dataclass(slots=True)
class ForecastDataset:
    X: pd.DataFrame
    y: pd.DataFrame
    target_dates: pd.Series


class AR1Forecaster:
    """Linear AR(1) on current PCA-factor moves."""

    def __init__(self, *, horizon_days: int = 1):
        self.horizon_days = horizon_days
        self.model = LinearRegression()
        self.target_columns_: list[str] = []

    def build_design(self, factor_moves: pd.DataFrame) -> ForecastDataset:
        target = factor_moves.shift(-self.horizon_days)
        valid_index = factor_moves.index[:-self.horizon_days]
        return ForecastDataset(
            X=factor_moves.loc[valid_index].copy(),
            y=target.loc[valid_index].copy(),
            target_dates=pd.Series(factor_moves.index[self.horizon_days :], index=valid_index),
        )

    def fit(self, X: pd.DataFrame, y: pd.DataFrame):
        self.target_columns_ = list(y.columns)
        self.model.fit(X.to_numpy(dtype=float), y.to_numpy(dtype=float))
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        predictions = self.model.predict(X.to_numpy(dtype=float))
        return pd.DataFrame(predictions, index=X.index, columns=self.target_columns_)


class HARForecaster:
    """HAR-style linear model using short/medium/long averages of factor moves."""

    def __init__(self, *, horizon_days: int = 1):
        self.horizon_days = horizon_days
        self.model = LinearRegression()
        self.target_columns_: list[str] = []

    def build_design(self, factor_moves: pd.DataFrame) -> ForecastDataset:
        feature_blocks = []
        for column in factor_moves.columns:
            series = factor_moves[column]
            feature_blocks.append(
                pd.DataFrame(
                    {
                        f"{column}_lag1": series,
                        f"{column}_mean5": series.rolling(5).mean(),
                        f"{column}_mean10": series.rolling(10).mean(),
                        f"{column}_mean20": series.rolling(20).mean(),
                    }
                )
            )
        X = pd.concat(feature_blocks, axis=1)
        y = factor_moves.shift(-self.horizon_days)
        valid_mask = ~(X.isna().any(axis=1) | y.isna().any(axis=1))
        valid_index = X.index[valid_mask]
        position_lookup = {date: idx for idx, date in enumerate(factor_moves.index)}
        target_dates = pd.Series(
            [factor_moves.index[position_lookup[date] + self.horizon_days] for date in valid_index],
            index=valid_index,
        )
        return ForecastDataset(X=X.loc[valid_index].copy(), y=y.loc[valid_index].copy(), target_dates=target_dates)

    def fit(self, X: pd.DataFrame, y: pd.DataFrame):
        self.target_columns_ = list(y.columns)
        self.model.fit(X.to_numpy(dtype=float), y.to_numpy(dtype=float))
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        predictions = self.model.predict(X.to_numpy(dtype=float))
        return pd.DataFrame(predictions, index=X.index, columns=self.target_columns_)


class MLPForecaster:
    """Small feed-forward network on lagged factor moves."""

    def __init__(
        self,
        *,
        horizon_days: int = 1,
        lookback_days: int = 20,
        hidden_layer_sizes: tuple[int, ...] = (24, 12),
        max_iter: int = 1200,
        random_state: int = 42,
    ):
        self.horizon_days = horizon_days
        self.lookback_days = lookback_days
        self.scaler = StandardScaler()
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            solver="adam",
            random_state=random_state,
            max_iter=max_iter,
        )
        self.target_columns_: list[str] = []

    def build_design(self, factor_moves: pd.DataFrame) -> ForecastDataset:
        rows: list[np.ndarray] = []
        y_rows: list[np.ndarray] = []
        origin_dates: list[pd.Timestamp] = []
        target_dates: list[pd.Timestamp] = []
        values = factor_moves.to_numpy(dtype=float)
        for idx in range(self.lookback_days - 1, len(factor_moves) - self.horizon_days):
            window = values[idx - self.lookback_days + 1 : idx + 1]
            rows.append(window.reshape(-1))
            y_rows.append(values[idx + self.horizon_days])
            origin_dates.append(pd.Timestamp(factor_moves.index[idx]))
            target_dates.append(pd.Timestamp(factor_moves.index[idx + self.horizon_days]))
        X = pd.DataFrame(rows, index=origin_dates)
        y = pd.DataFrame(y_rows, index=origin_dates, columns=factor_moves.columns)
        return ForecastDataset(X=X, y=y, target_dates=pd.Series(target_dates, index=origin_dates))

    def fit(self, X: pd.DataFrame, y: pd.DataFrame):
        self.target_columns_ = list(y.columns)
        X_scaled = self.scaler.fit_transform(X.to_numpy(dtype=float))
        self.model.fit(X_scaled, y.to_numpy(dtype=float))
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        X_scaled = self.scaler.transform(X.to_numpy(dtype=float))
        predictions = self.model.predict(X_scaled)
        return pd.DataFrame(predictions, index=X.index, columns=self.target_columns_)
