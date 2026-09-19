from __future__ import annotations

from p3.data_loader import load_synthetic_fixture
from p3.no_arb_checks import butterfly_check, calendar_check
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
