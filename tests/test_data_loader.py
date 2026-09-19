from __future__ import annotations

import sys
import types

import pandas as pd
import pytest

from p3.data_loader import REQUIRED_OPTION_COLUMNS, download_live_snapshot, load_synthetic_fixture, normalise_option_panel


def test_normalise_option_panel_schema(base_config):
    raw = pd.DataFrame(
        {
            "date": ["2024-01-02"],
            "expiration": ["2024-02-02"],
            "option_type": ["call"],
            "strike": [100.0],
            "bid": [2.0],
            "ask": [2.4],
            "implied_vol": [0.22],
            "spot": [101.0],
            "volume": [15],
            "open_interest": [120],
        }
    )
    normalized = normalise_option_panel(raw, base_config, source="unit")
    assert list(normalized.columns) == REQUIRED_OPTION_COLUMNS
    assert normalized.loc[0, "forward"] == normalized.loc[0, "spot"]
    assert normalized.loc[0, "dte"] > 0
    assert normalized.loc[0, "ttm"] > 0


def test_load_synthetic_fixture(base_config):
    panel, spot = load_synthetic_fixture(base_config)
    assert not panel.empty
    assert panel["date"].nunique() >= 50
    assert spot.index.is_monotonic_increasing
    assert panel["source"].eq("synthetic").all()
    assert panel["underlier"].eq("SYN").all()


def test_missing_synthetic_fixture_is_not_generated(base_config, tmp_path):
    base_config.paths.fixture_dir = tmp_path
    with pytest.raises(FileNotFoundError):
        load_synthetic_fixture(base_config)
    assert not base_config.fixture_file().exists()


def test_download_live_snapshot_with_fake_yfinance(base_config, monkeypatch, tmp_path):
    base_config.paths.cache_dir = tmp_path / "cache"
    base_config.market.max_snapshot_expiries = 2

    class FakeChain:
        def __init__(self):
            base = pd.DataFrame(
                {
                    "strike": [95.0, 100.0, 105.0],
                    "bid": [6.1, 3.2, 1.3],
                    "ask": [6.5, 3.5, 1.6],
                    "impliedVolatility": [0.21, 0.2, 0.23],
                    "volume": [10, 12, 11],
                    "openInterest": [100, 120, 90],
                }
            )
            self.calls = base.copy()
            self.puts = base.copy()

    class FakeTicker:
        def __init__(self, ticker: str):
            self.ticker = ticker
            self.options = ["2024-06-21", "2024-07-19"]

        def history(self, period: str, auto_adjust: bool = False):
            return pd.DataFrame(
                {
                    "Date": pd.date_range("2024-05-01", periods=5, freq="B"),
                    "Close": [500.0, 501.0, 503.0, 504.0, 505.0],
                }
            )

        def option_chain(self, expiration: str):
            return FakeChain()

    fake_module = types.SimpleNamespace(Ticker=FakeTicker)
    monkeypatch.setitem(sys.modules, "yfinance", fake_module)
    manifest = download_live_snapshot(base_config)
    assert manifest["n_rows"] > 0
    assert (base_config.paths.cache_dir / base_config.market.underlier.lower() / "options_snapshot_history.csv").exists()
