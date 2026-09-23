from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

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
