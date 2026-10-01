"""Offline synthetic checks for finite-strike variance and cache provenance."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from p3.data.build import checkpoint
from p3.data.quality import build_quality_cache
from p3.data.rates import DISCOUNT_SOURCE, PILLARS, ZeroCurve, load_zero_curve
from p3.data.storage import DailyParquet, write_days, write_frame, write_json
from p3.data.vix import build_vix_cache
from p3.implied_vol import black76_price
from p3.research.implied_variance import (
    discrete_variance,
    fill_interior,
    implied_variance_day,
    interpolate_thirty_day,
    observed_strip,
    study_tables,
)
from p3.research.run_implied_variance import (
    run_implied_variance_study,
    verified_forwards,
    verified_surface_day,
    verified_vix,
)
from p3.research.run_surfaces import _dependencies, _digest, _input_key, run_surface_study


@pytest.mark.parametrize("vol", [0.1, 0.2, 0.4, 0.8])
def test_synthetic_flat_vol_integral(vol):
    # Wide tails and dense strikes: absolute variance tolerance 1e-5.
    forward, discount, dte = 100.0, 0.997, 30
    strikes = np.arange(20.0, 300.01, 0.05)
    k0 = strikes[strikes <= forward][-1]
    prices = black76_price(forward=forward, strike=strikes, ttm=dte / 365, vol=vol,
                           discount_factor=discount, option_type=np.where(strikes <= k0, "put", "call"))
    # Numerically vanishing tail prices can be discarded before quadrature.
    mask = prices > 0
    result = discrete_variance(strikes[mask], prices[mask], forward=forward,
                               discount_factor=discount, dte=dte, k0=k0)
    assert result["status"] == "ok"
    assert result["variance"] == pytest.approx(vol**2, abs=1e-5)


def test_synthetic_irregular_widths_and_correction():
    strikes = np.array([70, 81, 89, 99, 103, 111, 120], dtype=float)
    prices = np.array([0.1, 0.2, 0.5, 2.0, 0.8, 0.3, 0.1])
    widths = np.array([11, 9.5, 9, 7, 6, 8.5, 9])
    expected = (2 * np.sum(widths * prices / (0.99 * strikes**2)) - (100 / 99 - 1)**2) * 365 / 30
    result = discrete_variance(strikes, prices, forward=100, discount_factor=0.99, dte=30, k0=99)
    assert result["variance"] == pytest.approx(expected)


@pytest.mark.parametrize("strikes,prices", [
    ([70, 80, 90, 100, 110, 120], [1] * 6),
    ([70, 80, 90, 100, 110, 110, 120], [1] * 7),
    ([70, 80, 90, 100, 110, 120, 115], [1] * 7),
    ([70, 80, 90, 100, 110, 120, 130], [1, 1, 1, np.nan, 1, 1, 1]),
    ([70, 80, 90, 100, 110, 120, 130], [1, 1, 1, -1, 1, 1, 1]),
    ([90, 100, 110, 120, 130, 140, 150], [1] * 7),
])
def test_synthetic_invalid_strip(strikes, prices):
    assert discrete_variance(strikes, prices, forward=100, discount_factor=1, dte=30, k0=100)[
        "status"] == "invalid_strip"


def test_synthetic_negative_integral_is_not_clipped():
    result = discrete_variance([70, 80, 90, 100, 110, 120, 130], [1e-8] * 7,
                               forward=105, discount_factor=1, dte=30, k0=100)
    assert result["status"] == "invalid_integral" and result["variance"] is None


def synthetic_strip(synthetic_chain, strikes=None):
    raw = synthetic_chain(date="2019-01-02", expiry="2019-02-01", rate=0, dividend=0, vol=0.3,
                          strikes=np.arange(80, 122, 2) if strikes is None else strikes)
    return raw, observed_strip(raw, forward=100, discount_factor=1, dte=30)


def synthetic_fit(dte=30):
    return {"status": "ok", "fit_success": True, "butterfly_pass": True,
            "a": 0.09 * dte / 365, "b": 0, "rho": 0, "m": 0, "sigma": 0.1,
            "date": "2019-01-02", "expiration": "2019-02-01", "dte": dte,
            "forward": 100.0, "discount_factor": 1.0}


def test_synthetic_k0_pair_is_averaged_and_vendor_values_ignored(synthetic_chain):
    raw, (result, strip) = synthetic_strip(synthetic_chain)
    put = raw.strike.eq(100) & raw.option_type.eq("put")
    raw.loc[put, ["bid", "ask"]] *= 1.1
    result, strip = observed_strip(raw, forward=100, discount_factor=1, dte=30)
    expected = raw.loc[raw.strike.eq(100), ["bid", "ask"]].to_numpy().mean()
    assert result["status"] == "ok"
    assert strip.set_index("strike").loc[100, "mid"] == pytest.approx(expected)
    assert result["finite_strike_truncation"]


@pytest.mark.parametrize("defect", ["missing_call", "zero_bid", "crossed", "wide", "bounds", "nonfinite"])
def test_synthetic_k0_failure_never_moves_to_lower_strike(synthetic_chain, defect):
    raw, _ = synthetic_strip(synthetic_chain)
    mask = raw.strike.eq(100) & raw.option_type.eq("call")
    if defect == "missing_call":
        raw = raw.loc[~mask]
    else:
        bid, ask = {"zero_bid": (0, 2), "crossed": (3, 2), "wide": (1, 5),
                    "bounds": (101, 102), "nonfinite": (np.nan, 2)}[defect]
        raw.loc[mask, "bid"], raw.loc[mask, "ask"] = bid, ask
    result, strip = observed_strip(raw, forward=100, discount_factor=1, dte=30)
    assert result["status"] == "invalid_k0_pair" and result["k0"] == 100 and strip is None


def test_synthetic_interior_fill_preserves_quotes_and_tails(synthetic_chain):
    strikes = np.array([80, 82, 84, 88, 90, 92, 96, 98, 100, 102, 104, 110, 112, 114, 120])
    _, (observed, strip) = synthetic_strip(synthetic_chain, strikes)
    filled, merged = fill_interior(strip, observed, synthetic_fit())
    assert filled["status"] == "ok" and filled["added_points"] == 6
    assert merged.strike.min() == 80 and merged.strike.max() == 120
    pd.testing.assert_series_equal(merged.set_index("strike").loc[strip.strike, "mid"].reset_index(drop=True),
                                   strip.mid, check_names=False)
    assert merged.strike.is_unique and filled["variance"] != observed["variance"]


@pytest.mark.parametrize("defect", ["missing", "unconverged", "butterfly", "nonfinite", "negative"])
def test_synthetic_fill_requires_accepted_svi(synthetic_chain, defect):
    _, (observed, strip) = synthetic_strip(synthetic_chain, [80, 82, 84, 90, 100, 102, 104, 110, 120])
    fit = synthetic_fit()
    if defect == "missing":
        fit = None
    elif defect == "unconverged":
        fit["fit_success"] = False
    elif defect == "butterfly":
        fit["butterfly_pass"] = False
    elif defect == "nonfinite":
        fit["a"] = np.nan
    else:
        fit["a"] = -1
    result, merged = fill_interior(strip, observed, fit)
    assert result["status"] in ("unavailable_svi", "invalid_svi")
    assert result["variance"] is None and merged is None


def test_synthetic_no_gap_needs_no_model_and_cap_precedes_allocation(synthetic_chain):
    _, (observed, strip) = synthetic_strip(synthetic_chain)
    result, merged = fill_interior(strip, observed, None)
    pd.testing.assert_frame_equal(merged, strip)
    assert result["variance"] == observed["variance"] and result["added_points"] == 0
    sparse = pd.DataFrame({"strike": [1, 2, 3, 4, 5, 6, 1e12], "mid": [1] * 7})
    result, merged = fill_interior(sparse, {"status": "ok"}, synthetic_fit())
    assert result["status"] == "fill_cap_exceeded" and merged is None


def test_synthetic_tenor_uses_total_variance_and_no_extrapolation():
    rows = [{"status": "ok", "dte": dte, "variance": variance, "added_points": 2}
            for dte, variance in [(15, 0.02), (21, 0.04), (42, 0.09), (60, 0.1)]]
    result = interpolate_thirty_day(rows)
    assert result["near_dte"] == 21 and result["far_dte"] == 42
    assert result["variance"] == pytest.approx(((12 / 21) * 21 * 0.04 + (9 / 21) * 42 * 0.09) / 30)
    assert result["added_points"] == 4
    exact = interpolate_thirty_day(rows + [{"status": "ok", "dte": 30, "variance": 0.07, "added_points": 3}])
    assert exact["variance"] == 0.07 and exact["added_points"] == 3
    assert interpolate_thirty_day(rows[:2])["status"] == "missing_bracket"
    assert interpolate_thirty_day(rows[2:])["status"] == "missing_bracket"
    assert interpolate_thirty_day([])["variance"] is None
    assert interpolate_thirty_day([{"status": "ok", "dte": 30, "variance": -1}])["variance"] is None


def test_synthetic_day_guards_and_missing_source(synthetic_chain):
    raw, _ = synthetic_strip(synthetic_chain)
    forwards = pd.DataFrame([{"date": pd.Timestamp("2019-01-02"), "expiration": pd.Timestamp("2019-02-01"),
                              "underlier": "SYN", "forward": 100., "discount_factor": 1.,
                              "forward_status": "parity"}])
    report = implied_variance_day(raw, forwards, [synthetic_fit()], "2019-01-02")
    assert report["observed"]["status"] == report["svi_filled"]["status"] == "ok"
    with pytest.raises(ValueError, match="requested date"):
        implied_variance_day(raw, forwards, [], "2019-01-03")
    with pytest.raises(ValueError, match="provenance"):
        implied_variance_day(raw, forwards, [{**synthetic_fit(), "forward": 102}], "2019-01-02")
    with pytest.raises(ValueError, match="Duplicate SVI"):
        implied_variance_day(raw, forwards, [synthetic_fit()] * 2, "2019-01-02")
    missing = implied_variance_day(pd.DataFrame(), pd.DataFrame(), [], "2019-01-03")
    assert missing["observed"]["status"] == "source_missing"
    daily, _, table = study_tables([report, missing], pd.DataFrame({
        "date": pd.to_datetime(["2019-01-02", "2019-01-03"]), "vix": [20, 999]}))
    assert pd.isna(daily.loc[1, "observed_variance"])
    full = table.loc[table.kind.eq("comparison") & table.period.eq("full")]
    assert (full.paired_vix_dates == 1).all() and full.correlation.isna().all()
    assert full.iloc[0].mean_gap_vol_points == pytest.approx(daily.loc[0, "observed_vol_points"] - 20)
    empty_daily, _, empty_table = study_tables([missing], pd.DataFrame({
        "date": pd.to_datetime(["2019-01-03"]), "vix": [20]}))
    assert empty_daily.observed_variance.isna().all()
    assert empty_table.loc[empty_table.kind.eq("comparison"), "rmse_vol_points"].isna().all()


@pytest.fixture
def synthetic_implied_cache(base_config, synthetic_chain, tmp_path):
    config = base_config
    config.paths.data_dir = tmp_path / "synthetic_input"
    raw_path = config.paths.cache_dir / "kaggle_iv" / "2019.parquet"
    panels = []
    for date in ["2019-01-02", "2019-01-04"]:
        panels.append(pd.concat([synthetic_chain(date=date,
            expiry=str((pd.Timestamp(date) + pd.Timedelta(days=dte)).date()),
                rate=0, dividend=0, vol=0.3, strikes=np.arange(80, 122, 2)).assign(spot_source="synthetic")
                                 for dte in (21, 42)], ignore_index=True))
    write_days(panels, raw_path)
    root = Path(__file__).parents[1] / "src" / "p3"
    # The synthetic chains carry a zero rate, so a flat zero curve reproduces
    # their discount factor of one exactly.
    rates_file = config.rates_file()
    write_frame(pd.DataFrame({"date": pd.to_datetime(["2019-01-02", "2019-01-04"]),
                              **{name: 0.0 for name in PILLARS}}), rates_file)
    curve = ZeroCurve(load_zero_curve(rates_file))
    filtered = config.paths.cache_dir / "filtered" / "kaggle_iv" / "2019.parquet"
    modules = ("data/storage.py", "data/quality.py", "data/rates.py", "data_loader.py",
               "forward.py", "implied_vol.py")
    checkpoint(filtered, [raw_path, rates_file],
               lambda: build_quality_cache(DailyParquet([raw_path]), 2019, filtered, config,
                                           source="synthetic", curve=curve),
               settings={"filters": config.quote_filters.model_dump(), "min_quotes": 7,
                         "discount_source": DISCOUNT_SOURCE},
               modules=[root / name for name in modules], companions=[filtered.with_name("2019_forwards.parquet")])
    vix_input = config.paths.data_dir / "real" / "VIXCLS.parquet"
    write_frame(pd.DataFrame({"date": pd.to_datetime(["2019-01-02", "2019-01-03", "2019-01-04"]),
                              "value": [20, np.nan, 22]}), vix_input)
    vix_output = config.paths.cache_dir / "vix" / "daily.parquet"
    checkpoint(vix_output, [vix_input], lambda: build_vix_cache(vix_input, vix_output),
               modules=[root / "data" / name for name in ("storage.py", "vix.py")])
    run_surface_study(config, start="2019-01-01", end="2019-01-04")
    return config


def test_synthetic_runner_resumes_and_keeps_missing_sessions(synthetic_implied_cache):
    config = synthetic_implied_cache
    kwargs = {"start": "2019-01-01", "end": "2019-01-04"}
    first = run_implied_variance_study(config, **kwargs)
    assert first["status"] == "partial" and first["cached_days"] == 0 and first["sessions"] == 3
    assert first["observed_dates"] == first["svi_filled_dates"] == first["source_dates"] == 2
    second = run_implied_variance_study(config, **kwargs)
    assert second["cached_days"] == 3 and second["run_id"] == first["run_id"]
    output = config.paths.cache_dir / "research" / "implied_variance" / "runs" / first["run_id"]
    daily = pd.read_parquet(output / "daily.parquet").set_index("date")
    assert pd.isna(daily.loc["2019-01-03", "observed_variance"])
    assert not (config.paths.results_dir / "published" / "implied_var_vs_vix.csv").exists()
    path = config.paths.cache_dir / "filtered" / "kaggle_iv" / "2019_forwards.parquet"
    frame = pd.read_parquet(path)
    frame.loc[0, "forward"] += 1
    write_frame(frame, path)
    with pytest.raises(ValueError, match="Forward cache"):
        verified_forwards(config.paths.cache_dir, 2019)
    vix_input = config.paths.data_dir / "real" / "VIXCLS.parquet"
    write_frame(pd.DataFrame({"date": pd.to_datetime(["2019-01-02"]), "value": [30]}), vix_input)
    with pytest.raises(ValueError, match="VIX cache"):
        verified_vix(config)


def test_synthetic_surface_checkpoint_rejects_corruption_and_missing(synthetic_implied_cache):
    cache = synthetic_implied_cache.paths.cache_dir
    key = _input_key(cache, 2019, _dependencies(), synthetic_implied_cache.rates_file())
    date = pd.Timestamp("2019-01-02")
    saved, _ = verified_surface_day(cache, key, date)
    assert saved["date"] == "2019-01-02"
    path = cache / "research" / "surfaces" / "checkpoints" / _digest(key) / "2019-01-02.json"
    corrupted = json.loads(path.read_text())
    corrupted["report"]["svi"] = []
    write_json(corrupted, path)
    with pytest.raises(ValueError, match="checksum"):
        verified_surface_day(cache, key, date)
    with pytest.raises(ValueError, match="unavailable"):
        verified_surface_day(cache, key, pd.Timestamp("2019-01-07"))


def test_runner_rejects_partial_publication_before_writes(base_config):
    with pytest.raises(ValueError, match="cannot publish"):
        run_implied_variance_study(base_config, limit=3, publish=True)
    assert not base_config.paths.cache_dir.exists()
