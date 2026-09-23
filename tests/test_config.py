from __future__ import annotations

import importlib.util
import socket
from pathlib import Path

import pytest

from p3.config import P3Config, ensure_run_directories, load_config


def test_default_paths_are_portable(repo_root, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config()
    assert config.paths.data_dir == repo_root / "data"
    assert config.paths.cache_dir == repo_root / ".cache"
    assert config.paths.lake_dir is None
    assert config.fixture_file() == repo_root / "data/fixtures/synthetic_option_panel.csv"


def test_environment_overrides_yaml_without_creating_inputs(repo_root, tmp_path, monkeypatch):
    for name in ("DATA", "LAKE", "CACHE"):
        monkeypatch.setenv(f"P3_{name}_DIR", str(tmp_path / name.lower()))
    config = load_config(repo_root / "configs/p3_snapshot.yaml")
    assert config.paths.data_dir == tmp_path / "data"
    assert config.paths.lake_dir == tmp_path / "lake"
    assert config.paths.cache_dir == tmp_path / "cache"
    assert not any(path.exists() for path in (config.paths.data_dir, config.paths.lake_dir, config.paths.cache_dir))
    assert config.fixture_file().parent == repo_root / "data/fixtures"


def test_relative_environment_paths_resolve_from_repository(repo_root, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("P3_DATA_DIR", "inputs")
    monkeypatch.setenv("P3_CACHE_DIR", "artifacts/cache")
    config = P3Config()
    assert config.paths.data_dir == repo_root / "inputs"
    assert config.paths.cache_dir == repo_root / "artifacts/cache"


def test_explicit_missing_config_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing configuration"):
        load_config(tmp_path / "missing.yaml")


def test_output_setup_does_not_create_input_directories(base_config, tmp_path):
    base_config.paths.data_dir = tmp_path / "input-data"
    base_config.paths.lake_dir = tmp_path / "input-lake"
    base_config.paths.fixture_dir = tmp_path / "input-fixtures"
    ensure_run_directories(base_config)
    assert base_config.results_path().is_dir()
    assert base_config.paths.cache_dir.is_dir()
    assert not base_config.paths.data_dir.exists()
    assert not base_config.paths.lake_dir.exists()
    assert not base_config.paths.fixture_dir.exists()


def test_horserace_cli_uses_data_environment(repo_root, tmp_path, monkeypatch):
    monkeypatch.setenv("P3_DATA_DIR", str(tmp_path))
    spec = importlib.util.spec_from_file_location("horserace_cli", repo_root / "scripts/run_forecast_horserace.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.parse_args([]).spot_csv == tmp_path / "real/snapshots/spot_history.csv"
    assert module.parse_args(["--spot-csv", "explicit.csv"]).spot_csv == Path("explicit.csv")


def test_default_suite_disallows_network_connections(request):
    if request.config.getoption("--run-network"):
        pytest.skip("Network explicitly enabled.")
    with pytest.raises(RuntimeError, match="Network access requires"):
        socket.create_connection(("127.0.0.1", 9))
