"""Offline quality checks on explicitly synthetic daily option chains."""

import json

import numpy as np
import pandas as pd
import pytest
from test_historical_data import synthetic_minutes

from p3.data.build import build, checkpoint, validate_paths
from p3.data.quality import build_quality_cache, clean_day, compare_day
from p3.data.quotes import normalize_quotes
from p3.data.rates import PILLARS
from p3.data.storage import DailyParquet, write_days


def test_synthetic_cleaning_matches_full_panel_and_carries_across_year(tmp_path, base_config, synthetic_chain):
    from p3.data_loader import normalise_option_panel

    first = synthetic_chain(date="2023-12-29", expiry="2024-06-30")
    second = synthetic_chain(date="2024-01-02", expiry="2024-06-30")
    second = second.loc[second.strike >= 104].copy()
    raw = [normalize_quotes(frame, source="synthetic") for frame in (first, second)]
    path = tmp_path / "synthetic.parquet"
    write_days(raw, path)
    output = tmp_path / "clean.parquet"
    report = build_quality_cache(DailyParquet([path]), 2024, output, base_config, source="synthetic")
    assert report["forward_status_counts"] == {"previous_day": 1}
    clean = pd.read_parquet(output)
    expected = normalise_option_panel(pd.concat(raw), base_config, source="synthetic")
    expected = expected.loc[expected.date.eq(pd.Timestamp("2024-01-02"))]
    np.testing.assert_allclose(clean.implied_vol, expected.implied_vol)
    assert report["kept_rows"] == len(clean)


def test_synthetic_all_rejected_day_has_quality_report(tmp_path, base_config, synthetic_chain):
    raw = normalize_quotes(synthetic_chain(), source="synthetic")
    raw["spot"] = np.nan
    path = tmp_path / "synthetic.parquet"
    write_days([raw], path)
    output = tmp_path / "clean.parquet"
    report = build_quality_cache(DailyParquet([path]), 2024, output, base_config, source="synthetic")
    assert report["kept_rows"] == 0
    assert report["missing_spot_rows"] == len(raw)
    assert report["days_below_five_usable_expiries"] == 1
    assert DailyParquet([output]).dates == []


def test_synthetic_crosscheck_uses_solved_not_vendor_iv(base_config, synthetic_chain):
    raw = normalize_quotes(synthetic_chain(), source="synthetic")
    other = raw.copy()
    other["vendor_iv"] = 999
    left, _, _ = clean_day(raw, None, base_config, source="synthetic")
    right, _, _ = clean_day(other, None, base_config, source="synthetic")
    row, mids, ivs = compare_day(raw, other, left, right)
    assert row["matched_quotes"] == len(raw)
    assert row["matched_filtered_iv_quotes"] == len(left)
    assert np.max(mids) == np.max(ivs) == 0
    other = other.iloc[:-1]
    row, _, _ = compare_day(raw, other, left, right)
    assert row["matched_quotes"] == len(raw) - 1


def test_checkpoint_reuses_only_complete_matching_outputs(tmp_path):
    source, destination = tmp_path / "source", tmp_path / "cache.parquet"
    companion = tmp_path / "extra.parquet"
    source.write_text("synthetic input")
    calls = []

    def run():
        calls.append(1)
        destination.write_text("synthetic output")
        companion.write_text("synthetic companion")
        return {"rows": 1}

    for _ in range(2):
        checkpoint(destination, [source], run, companions=[companion])
    assert len(calls) == 1
    companion.unlink()
    checkpoint(destination, [source], run, companions=[companion])
    assert len(calls) == 2
    source.write_text("changed synthetic input")
    checkpoint(destination, [source], run, companions=[companion])
    assert len(calls) == 3


def test_input_cache_overlap_rejected(base_config, tmp_path):
    base_config.paths.lake_dir = tmp_path / "lake"
    base_config.paths.cache_dir = tmp_path / "lake" / "cache"
    with pytest.raises(ValueError, match="separate"):
        validate_paths(base_config)


def test_synthetic_historical_build_end_to_end(tmp_path, base_config, synthetic_chain):
    base_config.paths.data_dir = tmp_path / "data"
    base_config.paths.lake_dir = tmp_path / "lake"
    real = base_config.paths.data_dir / "real"
    real.mkdir(parents=True)
    base_config.paths.lake_dir.mkdir()
    synthetic_minutes().to_csv(real / "spy_1min_2008_2021_cleaned.csv", index=False)
    pd.DataFrame({"date": ["2020-01-02"], "value": [20.0]}).to_parquet(real / "VIXCLS.parquet")
    pd.DataFrame({"date": pd.to_datetime(["2020-01-02"]),
                  **{name: 4.0 for name in PILLARS}}).to_parquet(real / "treasury_curve.parquet")
    chain = synthetic_chain(date="2020-01-02", expiry="2020-06-30")
    wide = chain.loc[chain.option_type.eq("call"), ["date", "expiration", "strike", "spot", "bid", "ask", "vendor_iv"]]
    wide = wide.rename(columns={"date": "QUOTE_DATE", "expiration": "EXPIRE_DATE", "strike": "STRIKE",
                                "spot": "UNDERLYING_LAST", "bid": "C_BID", "ask": "C_ASK", "vendor_iv": "C_IV"})
    for column in ("bid", "ask", "vendor_iv"):
        wide["P_" + ("IV" if column == "vendor_iv" else column.upper())] = chain.loc[
            chain.option_type.eq("put"), column].to_numpy()
    wide.rename(columns=lambda name: " [" + name + "]").to_csv(real / "spy_eod_options_2020_2022.csv", index=False)
    records = chain.rename(columns={"option_type": "type", "vendor_iv": "implied_volatility"}).astype(str).to_dict("records")
    (base_config.paths.lake_dir / "spy_options_data_20.json").write_text(json.dumps([records]))
    report = build(base_config, years=[2020])
    assert report["sources"]["kaggle_iv_2020"]["rows"] == len(chain)
    published = base_config.paths.results_dir / "published"
    cross = pd.read_csv(published / "source_crosscheck.csv")
    assert cross.median_absolute_mid_difference.iloc[0] == pytest.approx(0, abs=1e-12)
    assert cross.median_absolute_iv_difference.iloc[0] == pytest.approx(0, abs=1e-10)
    assert (published / "data_quality.json").is_file()
    assert build(base_config, years=[2020]) == report
