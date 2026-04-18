"""PCA on aligned total-variance surfaces."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from p3.svi_calibration import svi_total_variance


class SurfacePCA:
    """Align calibrated smiles onto a tenor/moneyness grid and run PCA."""

    def __init__(self, *, tenors_days: list[int], log_moneyness: list[float], n_components: int = 3):
        self.tenors_days = list(tenors_days)
        self.log_moneyness = list(log_moneyness)
        self.n_components = n_components
        self._pca = PCA(n_components=n_components)
        self.surface_columns_: list[str] = []
        self.change_mean_: pd.Series | None = None
        self.change_std_: pd.Series | None = None
        self.surface_frame_: pd.DataFrame | None = None
        self.scores_: pd.DataFrame | None = None

    @staticmethod
    def column_name(tenor_days: int, k: float) -> str:
        return f"tenor_{int(tenor_days):03d}_k_{k:+0.3f}"

    def center_column(self, tenor_days: int | None = None) -> str:
        tenor = tenor_days if tenor_days is not None else min(self.tenors_days, key=lambda value: abs(value))
        nearest_k = min(self.log_moneyness, key=lambda value: abs(value))
        return self.column_name(tenor, nearest_k)

    def build_surface_frame(self, calibration_df: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, float | pd.Timestamp]] = []
        target_ttms = np.asarray(self.tenors_days, dtype=float) / 365.0
        for date, date_df in calibration_df.groupby("date", sort=True):
            date_df = date_df.sort_values("ttm").reset_index(drop=True)
            row: dict[str, float | pd.Timestamp] = {"date": pd.Timestamp(date)}
            smile_ttms = date_df["ttm"].to_numpy(dtype=float)
            for tenor_days, ttm_target in zip(self.tenors_days, target_ttms, strict=True):
                values_by_smile = [
                    svi_total_variance(np.asarray(self.log_moneyness, dtype=float), params=smile_row)
                    for _, smile_row in date_df.iterrows()
                ]
                values_matrix = np.vstack(values_by_smile)
                interpolated = np.vstack(
                    [
                        np.interp(ttm_target, smile_ttms, values_matrix[:, column_idx], left=values_matrix[0, column_idx], right=values_matrix[-1, column_idx])
                        for column_idx in range(values_matrix.shape[1])
                    ]
                ).reshape(-1)
                for k, total_variance in zip(self.log_moneyness, interpolated, strict=True):
                    row[self.column_name(tenor_days, k)] = float(total_variance)
            rows.append(row)

        surface_frame = pd.DataFrame(rows).set_index("date").sort_index()
        self.surface_columns_ = [column for column in surface_frame.columns]
        self.surface_frame_ = surface_frame
        return surface_frame

    def fit(self, surfaces: pd.DataFrame) -> pd.DataFrame:
        changes = surfaces.diff().dropna()
        if len(changes) < max(self.n_components + 2, 10):
            raise ValueError("Not enough surface observations for PCA and forecasting.")
        mean = changes.mean(axis=0)
        std = changes.std(axis=0).replace(0.0, 1.0)
        standardized = (changes - mean) / std
        scores = self._pca.fit_transform(standardized.to_numpy(dtype=float))
        score_df = pd.DataFrame(
            scores,
            index=changes.index,
            columns=[f"PC{i + 1}" for i in range(self._pca.n_components_)],
        )
        self.change_mean_ = mean
        self.change_std_ = std
        self.scores_ = score_df
        return score_df

    def transform(self, surfaces: pd.DataFrame) -> pd.DataFrame:
        if self.change_mean_ is None or self.change_std_ is None:
            raise ValueError("SurfacePCA must be fit before calling transform.")
        changes = surfaces.diff().dropna()
        standardized = (changes - self.change_mean_) / self.change_std_
        scores = self._pca.transform(standardized.to_numpy(dtype=float))
        return pd.DataFrame(scores, index=changes.index, columns=[f"PC{i + 1}" for i in range(self._pca.n_components_)])

    def reconstruct_changes(self, scores: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if self.change_mean_ is None or self.change_std_ is None:
            raise ValueError("SurfacePCA must be fit before reconstructing changes.")
        if isinstance(scores, pd.DataFrame):
            score_index = scores.index
            score_values = scores.to_numpy(dtype=float)
        else:
            score_values = np.asarray(scores, dtype=float)
            score_index = None
        standardized = self._pca.inverse_transform(score_values)
        raw_changes = standardized * self.change_std_.to_numpy(dtype=float) + self.change_mean_.to_numpy(dtype=float)
        return pd.DataFrame(raw_changes, index=score_index, columns=self.surface_columns_)

    def explained_variance_ratio(self) -> np.ndarray:
        return self._pca.explained_variance_ratio_

    def loadings(self) -> pd.DataFrame:
        return pd.DataFrame(
            self._pca.components_.T,
            index=self.surface_columns_,
            columns=[f"PC{i + 1}" for i in range(self._pca.n_components_)],
        )
