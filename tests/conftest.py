from __future__ import annotations

from pathlib import Path

import pytest
import yaml
import numpy as np
import pandas as pd

from p3.config import load_config
from p3.implied_vol import black76_price


@pytest.fixture
def synthetic_chain():
    def build(*, date="2024-01-02", expiry="2024-07-02", spot=100.0,
              rate=0.04, dividend=0.015, vol=0.25, strikes=None):
        date, expiry = pd.Timestamp(date), pd.Timestamp(expiry)
        ttm = (expiry - date).days / 365
        forward = spot * np.exp((rate - dividend) * ttm)
        discount = np.exp(-rate * ttm)
        strikes = np.linspace(90, 110, 11) if strikes is None else np.asarray(strikes)
        frames = []
        for side in ("call", "put"):
            mid = black76_price(forward=forward, strike=strikes, ttm=ttm, vol=vol,
                                discount_factor=discount, option_type=side)
            frames.append(pd.DataFrame({
                "date": date, "expiration": expiry, "underlier": "SYN", "spot": spot,
                "dte": (expiry-date).days, "ttm": ttm, "option_type": side,
                "strike": strikes, "bid": mid * 0.99, "ask": mid * 1.01,
                "vendor_iv": 7.0, "source": "synthetic", "mid": -1.0,
                "forward": -1.0, "implied_vol": 1e-5,
            }))
        return pd.concat(frames, ignore_index=True)
    return build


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
