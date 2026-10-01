"""Offline synthetic workflow, failure status and published figure checks."""

import json

import pandas as pd
import pytest

from p3.research.figures import FIGURES, TABLES, render_figures
from p3.research.run_all import run_research


def test_synthetic_full_workflow_order_provenance_and_failure_recovery(base_config, monkeypatch):
    calls = []

    def synthetic_stage(name, files):
        def run(config, **options):
            calls.append((name, options))
            output = config.paths.results_dir / "published"
            output.mkdir(parents=True, exist_ok=True)
            for file in files:
                path = output / file
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("synthetic output\n")
            return {"status": "complete", "run_id": f"synthetic-{name}"}
        return run

    from p3.research import run_all

    for name, method, files in (("surface", "run_surface_study", TABLES[:2]),
                                ("implied", "run_implied_variance_study", TABLES[2:3]),
                                ("vrp", "run_vrp_study", TABLES[3:4]),
                                ("forecast", "run_forecast_study", TABLES[4:5]),
                                ("rough", "run_roughness_study", TABLES[5:]),
                                ("figures", "render_figures", [f"figures/{name}" for name in FIGURES])):
        monkeypatch.setattr(run_all, method, synthetic_stage(name, files))
    result = run_research(base_config)
    assert result["status"] == "complete"
    assert [name for name, _ in calls] == ["surface", "implied", "vrp", "forecast", "rough", "figures"]
    assert calls[2][1]["implied_run"] == calls[3][1]["implied_run"] == "synthetic-implied"
    assert len(result["published_outputs"]) == 10
    progress = base_config.paths.cache_dir / "research" / "full" / "progress.json"
    assert json.loads(progress.read_text())["status"] == "complete"

    def synthetic_failure(*args, **kwargs):
        raise ValueError("synthetic failure")

    monkeypatch.setattr(run_all, "run_vrp_study", synthetic_failure)
    with pytest.raises(ValueError, match="synthetic failure"):
        run_research(base_config)
    failed = json.loads(progress.read_text())
    assert failed["status"] == "failed" and failed["stage"] == "vrp"
    assert failed["completed_stages"] == ["surface_pca", "implied_variance"]


def test_figures_refuse_missing_tables_before_writes(base_config):
    with pytest.raises(FileNotFoundError):
        render_figures(base_config)
    assert not (base_config.paths.results_dir / "published" / "figures").exists()


def test_synthetic_figures_render_saved_numbers_without_external_inputs(base_config):
    root = base_config.paths.results_dir / "published"
    root.mkdir(parents=True)
    pd.DataFrame({"period": ["all"], "scope": ["slice"], "model": ["svi"],
                  "dte_bucket": ["7-30"], "iv_rmse_vol_points": [1.]}).to_csv(root / TABLES[0], index=False)
    pd.DataFrame({"scope": ["sample", "loading", "loading", "loading"], "period": ["full"] * 4,
                  "component": [None, 1, 2, 3], "variance_share": [None, .8, .15, .05]}).to_csv(root / TABLES[1], index=False)
    pd.DataFrame({"kind": ["comparison"], "variant": ["observed"], "period": ["2019"],
                  "available": [42]}).to_csv(root / TABLES[2], index=False)
    pd.DataFrame({"kind": ["vrp_distribution"], "scope": ["individual"], "implied_source": ["VIX"],
                  "realized_measure": ["intraday"], "period": ["2020"], "vrp_mean": [.01]}).to_csv(root / TABLES[3], index=False)
    pd.DataFrame({"kind": ["common_loss"] * 4, "group": ["primary_four_model"] * 4,
                  "loss": ["mse", "mse", "qlike", "qlike"], "horizon": [1, 1, 1, 1],
                  "model": ["HAR-RV"] * 4,
                  "forecast_variant": ["floored", "filtered", "floored", "filtered"],
                  "mean_loss": [1e-8, 1e-8, 1.8e5, -10]}).to_csv(root / TABLES[4], index=False)
    pd.DataFrame({"kind": ["roughness_estimate", "pricing_status"], "q": [2, None], "h": [.17, None],
                  "ci_lower": [.15, None], "ci_upper": [.19, None],
                  "status": ["ok", "no_eligible_smile"]}).to_csv(root / TABLES[5], index=False)
    result = render_figures(base_config)
    assert result["status"] == "complete"
    for name in FIGURES:
        image = root / "figures" / name
        assert image.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and image.stat().st_size > 5000
