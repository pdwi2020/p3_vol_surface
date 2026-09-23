from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from p3.data_loader import load_synthetic_fixture
from p3.pipeline import run


@pytest.mark.parametrize("weighting", ["vega", "inverse_spread"])
def test_pipeline_runs_offline_and_writes_outputs(config_path: Path, weighting):
    config = yaml.safe_load(config_path.read_text())
    config["calibration"]["weighting"] = weighting
    config_path.write_text(yaml.safe_dump(config))
    summary = run(config_path)
    results_dir = Path(summary["results_dir"])
    assert summary["n_calibrated_smiles"] > 0
    assert (results_dir / "cleaned_panel.csv").exists()
    assert (results_dir / "calibration_table.csv").exists()
    assert (results_dir / "forecast_metrics.csv").exists()
    assert (results_dir / "variance_swap_proxy.csv").exists()
    assert (results_dir / "summary.json").exists()
    assert (results_dir / "pca_explained_variance.png").exists()
    assert (results_dir / "forward_diagnostics.csv").exists()
    assert (results_dir / "quote_diagnostics.json").exists()
    calibration = pd.read_csv(results_dir / "calibration_table.csv")
    assert set(calibration["weighting"]) == {weighting}
    assert "butterfly_violation_count" in summary["no_arb"]
    assert "calendar_violation_count" in summary["no_arb"]
    assert "theta_violation_count" in summary["no_arb"]


@pytest.mark.parametrize("stage", ["surfaces", "pca"])
def test_partial_pipeline_stops_before_forecasts(config_path, base_config, monkeypatch, stage):
    panel, spot = load_synthetic_fixture(base_config)
    n_dates = 12 if stage == "pca" else 1
    dates = sorted(panel.date.unique())[:n_dates]
    panel = panel.loc[panel.date.isin(dates)].copy()
    monkeypatch.setattr("p3.pipeline.load_option_panel", lambda config: (panel, spot))
    monkeypatch.setattr("p3.pipeline._forecast_models", lambda *args: pytest.fail("Unexpected forecast stage"))
    summary = run(config_path, stage=stage)
    output = Path(summary["results_dir"])
    assert summary["stage"] == stage
    assert summary["n_surface_dates"] == n_dates
    assert (output / f"{stage}_summary.json").exists()
    assert (output / "calibration_table.csv").exists()
    assert (output / "pca_scores.csv").exists() == (stage == "pca")
    assert not (output / "forecast_metrics.csv").exists()


def test_unknown_pipeline_stage_is_rejected():
    with pytest.raises(ValueError, match="stage must be"):
        run(stage="unknown")
