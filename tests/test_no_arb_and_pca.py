from __future__ import annotations

import numpy as np
import pandas as pd

from p3.data_loader import load_synthetic_fixture
from p3.evaluation import no_arb_pass_rates
from p3.no_arb_checks import butterfly_check, butterfly_density, calendar_check
from p3.surface_pca import SurfacePCA
from p3.svi_calibration import SVICalibrator


def _calibrated_fixture(base_config):
    panel, _ = load_synthetic_fixture(base_config)
    subset_dates = sorted(panel["date"].unique())[:25]
    panel = panel.loc[panel["date"].isin(subset_dates)].copy()
    calibrator = SVICalibrator(
        bounds=base_config.calibration.bounds,
        optimizer=base_config.calibration.optimizer,
        min_quotes_per_smile=base_config.calibration.min_quotes_per_smile,
        maxiter=base_config.calibration.maxiter,
    )
    return calibrator.fit(panel)


def test_butterfly_and_calendar_checks_pass_on_fixture(base_config):
    calibration = _calibrated_fixture(base_config)
    row = calibration.iloc[0]
    butterfly = butterfly_check(row, forward=float(row["forward"]), ttm=float(row["ttm"]))
    calendar = calendar_check(calibration.loc[calibration["date"] == calibration["date"].iloc[0]])
    assert butterfly["butterfly_pass"] is True
    assert calendar["calendar_pass"] is True


def test_surface_pca_builds_expected_grid(base_config):
    calibration = _calibrated_fixture(base_config)
    surface_pca = SurfacePCA(
        tenors_days=base_config.grid.tenors_days,
        log_moneyness=base_config.grid.log_moneyness,
        n_components=base_config.forecast.n_pcs,
    )
    surfaces = surface_pca.build_surface_frame(calibration)
    scores = surface_pca.fit(surfaces)
    reconstructed = surface_pca.reconstruct_changes(scores.head())
    assert surfaces.shape[1] == len(base_config.grid.tenors_days) * len(base_config.grid.log_moneyness)
    assert scores.shape[1] == base_config.forecast.n_pcs
    assert reconstructed.shape[1] == surfaces.shape[1]


def test_flat_variance_has_unit_density_factor():
    params = {"a": 0.04, "b": 0., "rho": 0., "m": 0., "sigma": 0.2}
    np.testing.assert_allclose(butterfly_density(np.linspace(-3, 3, 101), params), 1)
    result = butterfly_check(params, forward=100, ttm=1)
    assert result["butterfly_pass"]
    assert result["butterfly_violation_count"] == 0


def test_arbitrage_free_smile_and_butterfly_violation():
    good = {"a": 0.02, "b": 0.05, "rho": -0.3, "m": 0., "sigma": 0.2}
    assert butterfly_check(good, forward=100, ttm=1)["butterfly_pass"]
    bad = {"a": 0.001, "b": 1.5, "rho": -0.9, "m": 0., "sigma": 0.05}
    result = butterfly_check(bad, forward=100, ttm=1)
    assert not result["butterfly_pass"]
    assert result["minimum_g"] < 0
    assert result["butterfly_violation_count"] > 0
    assert not result["wing_slope_pass"]
    invalid = butterfly_check({**good, "a": -1}, forward=100, ttm=1)
    assert not invalid["butterfly_pass"]
    assert not invalid["parameters_valid"]


def test_calendar_theta_violation_is_counted_even_off_grid():
    parameters = {"b": 0., "rho": 0., "m": 0., "sigma": 0.2}
    smiles = pd.DataFrame([{**parameters, "a": 0.04, "ttm": 0.5},
                           {**parameters, "a": 0.03, "ttm": 1.}])
    bad = calendar_check(smiles, k_grid=np.array([-0.3, -0.1, 0.2]))
    assert not bad["calendar_pass"] and not bad["theta_pass"]
    assert bad["theta_violation_count"] == 1
    assert bad["calendar_violation_count"] == 4
    smiles.loc[1, "a"] = 0.05
    good = calendar_check(smiles)
    assert good["calendar_pass"] and good["theta_pass"]
    assert good["calendar_violation_count"] == 0
    summary = no_arb_pass_rates(pd.DataFrame([{"butterfly_pass": False, "butterfly_violation_count": 3}]),
                                pd.DataFrame([bad]))
    assert summary["butterfly_failed_smiles"] == 1
    assert summary["butterfly_violation_count"] == 3
    assert summary["calendar_failed_dates"] == 1
    assert summary["theta_violation_count"] == 1


def test_empty_no_arb_summary_has_zero_counts():
    summary = no_arb_pass_rates(pd.DataFrame(), pd.DataFrame())
    assert all(value == 0 for value in summary.values())
