from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from p3.data_loader import load_synthetic_fixture
from p3.svi_calibration import SVICalibrator, svi_derivatives, svi_total_variance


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


def test_analytic_svi_derivatives_match_finite_differences():
    params = {"a": 0.01, "b": 0.08, "rho": -0.4, "m": -0.01, "sigma": 0.16}
    k = np.linspace(-0.5, 0.5, 31)
    step = 1e-4
    first, second = svi_derivatives(k, params)
    above, at, below = [svi_total_variance(k + dx, params) for dx in [step, 0, -step]]
    np.testing.assert_allclose(first, (above-below)/(2*step), atol=1e-8)
    np.testing.assert_allclose(second, (above-2*at+below)/step**2, atol=1e-7)


def test_vega_weights_emphasize_atm_information(base_config):
    smile = _synthetic_smile({"a": 0.01, "b": 0.001, "rho": 0, "m": 0, "sigma": 0.2})
    smile["implied_vol"] = 0.25
    weights = SVICalibrator(bounds=base_config.calibration.bounds).quote_weights(smile)
    assert weights.mean() == pytest.approx(1)
    assert weights[4] > weights[0] and weights[4] > weights[-1]


def test_inverse_spread_fit_reduces_wide_quote_outlier_influence(base_config):
    params = {"a": 0.012, "b": 0.04, "rho": -0.4, "m": -0.01, "sigma": 0.16}
    clean = _synthetic_smile(params, ttm=0.5)
    noisy = clean.copy()
    noisy.loc[noisy.index[-1], "implied_vol"] += 0.4
    noisy["bid"], noisy["ask"] = 10.0, 10.1
    calibrator = SVICalibrator(bounds=base_config.calibration.bounds, weighting="inverse_spread", maxiter=800)
    equal_fit = calibrator.fit_smile(noisy)
    noisy.loc[noisy.index[-1], "ask"] = 20.0
    weighted_fit = calibrator.fit_smile(noisy)
    target = clean.implied_vol.to_numpy()**2 * 0.5
    errors = [np.mean((svi_total_variance(clean.log_moneyness.to_numpy(), fit.params)-target)**2)
              for fit in (equal_fit, weighted_fit)]
    assert weighted_fit.success
    assert errors[1] < errors[0] / 5


def test_invalid_weights_fail_explicitly(base_config):
    smile = _synthetic_smile({"a": 0.01, "b": 0.01, "rho": 0, "m": 0, "sigma": 0.2})
    with pytest.raises(ValueError, match="weighting"):
        SVICalibrator(bounds=base_config.calibration.bounds, weighting="unknown")
    calibrator = SVICalibrator(bounds=base_config.calibration.bounds, weighting="inverse_spread")
    with pytest.raises(ValueError, match="bid and ask"):
        calibrator.fit_smile(smile)
    with pytest.raises(ValueError, match="spreads"):
        calibrator.fit_smile(smile.assign(bid=2, ask=1))
    with pytest.raises(ValueError, match="finite quotes"):
        calibrator.fit_smile(smile.assign(implied_vol=np.nan))
