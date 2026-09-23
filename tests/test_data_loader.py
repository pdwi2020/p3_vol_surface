from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd
import pytest

from p3.data_loader import (
    REQUIRED_OPTION_COLUMNS,
    download_live_snapshot,
    load_snapshot_cache,
    load_synthetic_fixture,
    normalise_option_panel,
)


def test_single_quote_without_parity_is_rejected(base_config):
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
    assert normalized.empty
    assert normalized.attrs["quote_diagnostics"]["forward_fit_failures"] == 1


def test_normalise_ignores_vendor_iv_forward_mid_and_ttm(base_config, synthetic_chain):
    raw = synthetic_chain().assign(ttm=100, volume=0, open_interest=0)
    normalized = normalise_option_panel(raw, base_config, source="synthetic")
    assert list(normalized.columns) == REQUIRED_OPTION_COLUMNS
    assert len(normalized) == 11
    np.testing.assert_allclose(normalized.implied_vol, 0.25, atol=1e-10)
    np.testing.assert_allclose(normalized.ttm, normalized.dte / 365)
    np.testing.assert_allclose(normalized.total_variance, normalized.implied_vol**2 * normalized.ttm)
    assert normalized.vendor_iv.eq(7).all()
    assert normalized.forward_status.eq("parity").all()
    assert (normalized.mid > 0).all()
    assert (normalized.forward > normalized.spot).all()
    without_iv = normalise_option_panel(raw.drop(columns=["vendor_iv", "implied_vol"]), base_config, source="synthetic")
    np.testing.assert_allclose(without_iv.implied_vol, normalized.implied_vol)
    assert without_iv.vendor_iv.isna().all()


def test_empty_or_entirely_invalid_chain_is_reported(base_config, synthetic_chain):
    for raw in (synthetic_chain().iloc[:0], synthetic_chain().assign(bid=-1)):
        normalized = normalise_option_panel(raw, base_config, source="synthetic")
        assert normalized.empty
        assert list(normalized.columns) == REQUIRED_OPTION_COLUMNS
        assert normalized.attrs["quote_diagnostics"]["kept_rows"] == 0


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


def test_download_live_snapshot_with_fake_yfinance(base_config, monkeypatch, tmp_path, synthetic_chain):
    base_config.paths.cache_dir = tmp_path / "cache"
    base_config.market.max_snapshot_expiries = 2

    class FakeChain:
        def __init__(self, expiration):
            base = synthetic_chain(date="2024-05-07", expiry=expiration, spot=505,
                                   strikes=np.linspace(460, 550, 11))
            base["impliedVolatility"], base["volume"], base["openInterest"] = 7., 10, 100
            self.calls = base.loc[base.option_type.eq("call")].copy()
            self.puts = base.loc[base.option_type.eq("put")].copy()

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
            return FakeChain(expiration)

    fake_module = types.SimpleNamespace(Ticker=FakeTicker)
    monkeypatch.setitem(sys.modules, "yfinance", fake_module)
    manifest = download_live_snapshot(base_config)
    assert manifest["n_rows"] > 0
    assert (base_config.paths.cache_dir / base_config.market.underlier.lower() / "options_snapshot_history.csv").exists()
    loaded, _ = load_snapshot_cache(base_config)
    assert len(loaded) == manifest["n_rows"]
    np.testing.assert_allclose(loaded.implied_vol, 0.25, atol=1e-10)
    raw = pd.read_csv(base_config.paths.cache_dir / base_config.market.underlier.lower() / "options_snapshot_history.csv")
    assert set(raw.option_type) == {"call", "put"}
    assert len(raw) == 2 * len(loaded)
