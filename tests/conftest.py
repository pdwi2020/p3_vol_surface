from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from p3.config import load_config


@pytest.fixture
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def base_config(tmp_path: Path, repo_root: Path):
    config = load_config(repo_root / "configs" / "p3_fixture.yaml")
    config.calibration.calibration_method = "svi"
    config.run_name = "pytest_run"
    config.paths.results_dir = tmp_path / "results"
    config.paths.cache_dir = tmp_path / "cache"
    config.paths.alpha_trace_dir = tmp_path / "alpha_trace"
    return config


@pytest.fixture
def config_path(tmp_path: Path, repo_root: Path) -> Path:
    raw = yaml.safe_load((repo_root / "configs" / "p3_fixture.yaml").read_text())
    raw["calibration"]["calibration_method"] = "svi"
    raw["run_name"] = "pytest_run"
    raw["paths"]["results_dir"] = str(tmp_path / "results")
    raw["paths"]["cache_dir"] = str(tmp_path / "cache")
    raw["paths"]["alpha_trace_dir"] = str(tmp_path / "alpha_trace")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path
