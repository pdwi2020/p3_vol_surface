"""Synthetic surface, PCA and checkpoint regression tests; no market files."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from p3.data.build import fingerprint
from p3.data.rates import DISCOUNT_SOURCE, PILLARS
from p3.data.storage import write_days, write_frame, write_json
from p3.research.alignment import xnys_sessions
from p3.research.run_surfaces import _day_checkpoint, run_surface_study
from p3.research.surface_pca import fit_grid_pca, surface_pca_study
from p3.research.surfaces import (
    GRID_COLUMNS,
    K_GRID,
    TENORS,
    dte_bucket,
    fit_surface_day,
    summarize_surfaces,
    surface_grid,
)
from p3.ssvi import SSVIParams, fit_ssvi_surface, ssvi_total_variance
from p3.svi_calibration import SVICalibrator, svi_total_variance


@pytest.fixture
def synthetic_surface():
    def build(date="2019-01-02", dtes=(21, 60, 90, 180, 400)):
        date = pd.Timestamp(date)
        params = SSVIParams(
            theta_t={d / 365: 0.04 * d / 365 for d in dtes}, rho=-0.4, phi_params={"eta": 0.7, "gamma": 0.25}
        )
        k = np.linspace(-0.35, 0.25, 31)
        frames = []
        for dte in dtes:
            ttm = dte / 365
            frames.append(
                pd.DataFrame(
                    {
                        "date": date,
                        "expiration": date + pd.Timedelta(days=dte),
                        "dte": dte,
                        "ttm": ttm,
                        "spot": 100.0,
                        "forward": 100.0,
                        "discount_factor": 1.0,
                        "strike": 100 * np.exp(k),
                        "log_moneyness": k,
                        "option_type": np.where(k < 0, "put", "call"),
                        "implied_vol": np.sqrt(ssvi_total_variance(k, ttm, params) / ttm),
                        "source": "synthetic",
                    }
                )
            )
        return pd.concat(frames, ignore_index=True), params

    return build


def test_synthetic_daily_surface_diagnostics_and_vol_units(synthetic_surface):
    panel, _ = synthetic_surface()
    report = fit_surface_day(panel, panel.date.iloc[0])
    assert report["surface_status"] == "ok"
    assert report["grid"]["status"] == "ok" and len(report["grid"]["values"]) == 55
    assert report["grid"]["extrapolated_fraction"] == 0
    assert len(report["svi"]) == len(report["ssvi"]) == 5
    for model in ("svi", "ssvi"):
        assert all(row["status"] == "ok" for row in report[model])
        assert all(row["checked_points"] == 801 for row in report[model])
        for row in report[model]:
            smile = panel.loc[panel.dte == row["dte"]]
            predicted_iv = np.sqrt(svi_total_variance(smile.log_moneyness.to_numpy(), row) / row["ttm"])
            expected_rmse = 100 * np.sqrt(np.mean((predicted_iv - smile.implied_vol.to_numpy()) ** 2))
            assert row["iv_rmse_vol_points"] == pytest.approx(expected_rmse, rel=1e-12)
        assert report["calendar"][model]["checked_pairs"] == 4 * 801
        assert report["calendar"][model]["theta_checked_pairs"] == 4
    summary = summarize_surfaces([report])
    row = summary.loc[(summary.period == "all") & (summary.model == "svi") & (summary.dte_bucket == "7-30")].iloc[0]
    assert row.quotes_scored == 31 and row.accepted_slices == 1
    assert row.iv_rmse_vol_points == pytest.approx(report["svi"][0]["iv_rmse_vol_points"])


def test_explicit_theta_seed_uses_fixed_initialization_without_refits(synthetic_surface, monkeypatch):
    panel, params = synthetic_surface()
    starts = []

    def synthetic_minimize(fun, x0, **kwargs):
        starts.append(x0.copy())
        return SimpleNamespace(success=True, x=x0, fun=fun(x0), nit=0)

    def forbidden_refit(*args, **kwargs):
        pytest.fail("An explicit seed must not refit SVI.")

    monkeypatch.setattr("p3.ssvi.minimize", synthetic_minimize)
    monkeypatch.setattr("p3.ssvi._surface_theta_seed", forbidden_refit)
    fitted = fit_ssvi_surface(panel, seed_theta_t=params.theta_t)
    np.testing.assert_array_equal(starts[0], [-0.4, 0.8, 0.25])
    assert fitted.success and fitted.params.theta_t == params.theta_t
    with pytest.raises(ValueError, match="seeds"):
        fit_ssvi_surface(panel, seed_theta_t={1.0: 0.04})
    with pytest.raises(ValueError, match="Initial"):
        fit_ssvi_surface(panel, seed_theta_t=params.theta_t, init_params={"eta": -1})


def test_failed_svi_never_enters_ssvi_seed(synthetic_surface, monkeypatch):
    panel, _ = synthetic_surface(dtes=(21, 60, 90, 180, 400, 500))
    original = SVICalibrator.fit_smile

    def fail_first(self, smile):
        fitted = original(self, smile)
        if smile.dte.iloc[0] == 21:
            fitted.success = False
        return fitted

    monkeypatch.setattr(SVICalibrator, "fit_smile", fail_first)
    report = fit_surface_day(panel, panel.date.iloc[0])
    assert report["svi"][0]["status"] == "fit_failed" and "a" not in report["svi"][0]
    assert report["surface_status"] == "ok"
    assert min(map(float, report["ssvi_params"]["theta_t"])) == 60 / 365
    assert report["grid"]["status"] == "maturity_not_bracketed"
    assert any(row["status"] == "excluded_slice" for row in report["ssvi"])


def test_insufficient_expiries_and_failed_ssvi_remain_unavailable(synthetic_surface, monkeypatch):
    panel, _ = synthetic_surface(dtes=(21, 60, 90, 180))
    report = fit_surface_day(panel, panel.date.iloc[0])
    assert report["surface_status"] == "insufficient_converged_expiries"
    assert report["grid"]["values"] is None and report["ssvi_params"] is None
    panel, params = synthetic_surface()
    monkeypatch.setattr(
        "p3.research.surfaces.fit_ssvi_surface",
        lambda *args, **kwargs: SimpleNamespace(success=False, params=params, iterations=200, objective=0.1),
    )
    failed = fit_surface_day(panel, panel.date.iloc[0])
    assert failed["surface_status"] == "fit_failed"
    assert failed["grid"]["values"] is None
    assert len(failed["ssvi"]) == 5 and all(row["status"] == "fit_failed" for row in failed["ssvi"])


def test_grid_uses_iv_and_refuses_maturity_extrapolation(synthetic_surface):
    _, params = synthetic_surface()
    support = pd.DataFrame({"ttm": list(params.theta_t), "k_min": -0.1, "k_max": 0.1})
    grid = surface_grid(params, support)
    assert grid["status"] == "ok"
    expected = np.concatenate([np.sqrt(ssvi_total_variance(K_GRID, d / 365, params) / (d / 365)) for d in TENORS])
    np.testing.assert_allclose(grid["values"], expected)
    assert grid["extrapolated_fraction"] == pytest.approx(6 / 11)
    _, short = synthetic_surface(dtes=(21, 60, 90, 180, 300))
    assert surface_grid(short, support)["status"] == "maturity_not_bracketed"


@pytest.mark.parametrize(
    "dte,expected",
    [
        (7, "7-30"),
        (30, "7-30"),
        (31, "31-90"),
        (90, "31-90"),
        (91, "91-180"),
        (180, "91-180"),
        (181, "181-365"),
        (365, "181-365"),
        (366, "366-730"),
        (730, "366-730"),
    ],
)
def test_dte_bucket_boundaries(dte, expected):
    assert dte_bucket(dte) == expected


def test_invalid_daily_panel_rejected_and_empty_day_labelled(synthetic_surface):
    panel, _ = synthetic_surface()
    with pytest.raises(ValueError, match="distinct"):
        fit_surface_day(pd.concat([panel, panel.iloc[:1]]), panel.date.iloc[0])
    panel.loc[0, "dte"] += 1
    with pytest.raises(ValueError, match="ACT/365"):
        fit_surface_day(panel, panel.date.iloc[0])
    assert fit_surface_day(pd.DataFrame(), pd.Timestamp("2019-01-02"))["surface_status"] == "no_filtered_quotes"


def synthetic_grid():
    sessions = xnys_sessions("2019-01-01", "2024-12-31")
    rng = np.random.default_rng(1701)
    basis, _ = np.linalg.qr(rng.normal(size=(55, 3)))
    increments = rng.normal(size=(len(sessions), 3)) * [0.004, 0.001, 0.0002]
    return pd.DataFrame(0.5 + np.cumsum(increments @ basis.T, axis=0), index=sessions, columns=GRID_COLUMNS)


def test_pca_is_unstandardized_and_does_not_bridge_gaps():
    grid = synthetic_grid()
    grid.iloc[20] = np.nan
    fitted = fit_grid_pca(grid)
    assert fitted["status"] == "ok" and fitted["change_n"] == len(grid) - 3
    changes = grid.diff().dropna().to_numpy()
    _, singular, vectors = np.linalg.svd(changes - changes.mean(axis=0), full_matrices=False)
    np.testing.assert_allclose(fitted["shares"], singular[:3] ** 2 / (singular**2).sum())
    assert fitted["shares"][0] > 0.9
    for row, expected in zip(fitted["loadings"], vectors, strict=False):
        row = np.asarray(row)
        assert row[np.argmax(np.abs(row))] > 0
        assert abs(row @ expected) == pytest.approx(1.0)
    assert fitted["residual_share"] < 1e-10
    assert fitted["rank"] == 3
    assert fit_grid_pca(grid.iloc[:30])["status"] == "insufficient_changes"
    with pytest.raises(ValueError, match="every XNYS"):
        fit_grid_pca(grid.drop(grid.index[20]))


def test_pca_subperiods_stability_and_unavailable_groups():
    grid = synthetic_grid()
    table, fits = surface_pca_study(grid)
    assert all(result["status"] == "ok" for result in fits.values())
    assert len(table.loc[table.scope == "loading"]) == 4 * 3 * 55
    assert table.loc[table.scope == "principal_angle", "angle_radians"].max() < 1e-10
    assert table.loc[table.scope == "loading_correlation", "absolute_correlation"].between(0, 1 + 1e-12).all()
    _, limited = surface_pca_study(grid.loc[:"2021-12-31"])
    assert limited["2022-2024"]["status"] == "insufficient_changes"
    constant = grid * 0.0 + 0.2
    assert fit_grid_pca(constant)["status"] == "degenerate_variance"


def test_day_checkpoint_resume_key_change_and_corruption(tmp_path):
    path = tmp_path / "synthetic.json"
    date = pd.Timestamp("2019-01-02")
    count = []

    def build():
        count.append(1)
        return {"date": "2019-01-02", "value": np.nan}

    report, cached, _ = _day_checkpoint(path, {"schema": 1}, date, build)
    assert report["value"] is None and not cached
    assert _day_checkpoint(path, {"schema": 1}, date, build)[1]
    assert not _day_checkpoint(path, {"schema": 2}, date, build)[1]
    saved = json.loads(path.read_text())
    saved["report"]["value"] = 100
    write_json(saved, path)
    assert not _day_checkpoint(path, {"schema": 2}, date, build)[1]
    assert len(count) == 3


def _synthetic_caches(config, panels):
    config.paths.data_dir = config.paths.cache_dir.parent / "synthetic_input"
    cache = config.paths.cache_dir
    raw = cache / "kaggle_iv" / "2019.parquet"
    filtered = cache / "filtered" / "kaggle_iv" / "2019.parquet"
    write_days(panels, raw)
    write_days(panels, filtered)
    rates_file = config.rates_file()
    rates_file.parent.mkdir(parents=True, exist_ok=True)
    write_frame(pd.DataFrame({"date": pd.to_datetime(["2019-01-02"]),
                              **{name: 0.0 for name in PILLARS}}), rates_file)
    root = Path(__file__).parents[1] / "src" / "p3"
    modules = ("data/storage.py", "data/quality.py", "data/rates.py", "data_loader.py",
               "forward.py", "implied_vol.py")
    saved = {
        "output": fingerprint(filtered),
        "key": {
            "inputs": [fingerprint(raw), fingerprint(rates_file)],
            "settings": {"filters": config.quote_filters.model_dump(), "min_quotes": 7,
                         "discount_source": DISCOUNT_SOURCE},
            "code": {Path(name).name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in modules},
        },
    }
    write_json(saved, filtered.with_suffix(".manifest.json"))
    return filtered.with_suffix(".manifest.json")


def test_runner_resumes_synthetic_days_keeps_missing_session_and_rejects_stale_cache(base_config, synthetic_surface):
    panels = [synthetic_surface(date)[0] for date in ("2019-01-02", "2019-01-04")]
    manifest = _synthetic_caches(base_config, panels)
    result = run_surface_study(base_config, start="2019-01-01", end="2019-01-04")
    assert result["status"] == "partial" and result["sessions"] == 3 and result["cached_days"] == 0
    assert result["source_dates"] == result["complete_grids"] == 2
    output = base_config.paths.cache_dir / "research" / "surfaces" / "runs" / result["run_id"]
    grid = pd.read_parquet(output / "iv_grid.parquet").set_index("date")
    assert grid.loc["2019-01-03"].isna().all()
    assert not (base_config.paths.results_dir / "published" / "pca.csv").exists()
    resumed = run_surface_study(base_config, start="2019-01-01", end="2019-01-04")
    assert resumed["cached_days"] == 3 and resumed["run_id"] == result["run_id"]
    saved = json.loads(manifest.read_text())
    saved["key"]["settings"]["filters"]["max_relative_spread"] = 0.8
    write_json(saved, manifest)
    with pytest.raises(ValueError, match="unregistered"):
        run_surface_study(base_config, start="2019-01-01", end="2019-01-04")


def test_runner_refuses_partial_publication_before_writes(base_config):
    with pytest.raises(ValueError, match="cannot publish"):
        run_surface_study(base_config, limit=3, publish=True)
    assert not base_config.paths.cache_dir.exists()
