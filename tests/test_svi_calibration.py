from __future__ import annotations

import numpy as np
import pandas as pd

from p3.data_loader import load_synthetic_fixture
from p3.svi_calibration import SVICalibrator, svi_total_variance


def _synthetic_smile(params: dict[str, float], *, ttm: float = 30 / 365.0) -> pd.DataFrame:
    k = np.linspace(-0.2, 0.2, 9)
    total_var = svi_total_variance(k, params)
    return pd.DataFrame(
        {
            "date": pd.Timestamp("2024-01-02"),
            "expiration": pd.Timestamp("2024-02-01"),
            "dte": 30,
            "ttm": ttm,
            "spot": 100.0,
            "forward": 100.0,
            "log_moneyness": k,
            "implied_vol": np.sqrt(total_var / ttm),
        }
    )


def test_svi_fit_recovers_total_variance(base_config):
    params = {"a": 0.0012, "b": 0.012, "rho": -0.4, "m": -0.01, "sigma": 0.16}
    smile = _synthetic_smile(params)
    calibrator = SVICalibrator(
        bounds=base_config.calibration.bounds,
        optimizer=base_config.calibration.optimizer,
        min_quotes_per_smile=base_config.calibration.min_quotes_per_smile,
        maxiter=base_config.calibration.maxiter,
    )
    fit = calibrator.fit_smile(smile)
    fitted = svi_total_variance(smile["log_moneyness"].to_numpy(), fit.params)
    target = svi_total_variance(smile["log_moneyness"].to_numpy(), params)
    assert np.sqrt(np.mean((fitted - target) ** 2)) < 2e-4


def test_svi_fit_panel_returns_expected_smiles(base_config):
    panel, _ = load_synthetic_fixture(base_config)
    subset_dates = sorted(panel["date"].unique())[:3]
    subset = panel.loc[panel["date"].isin(subset_dates)].copy()
    calibrator = SVICalibrator(
        bounds=base_config.calibration.bounds,
        optimizer=base_config.calibration.optimizer,
        min_quotes_per_smile=base_config.calibration.min_quotes_per_smile,
        maxiter=base_config.calibration.maxiter,
    )
    calibration = calibrator.fit(subset)
    assert len(calibration) == len(subset_dates) * len(base_config.grid.tenors_days)
    assert calibration["fit_success"].all()
