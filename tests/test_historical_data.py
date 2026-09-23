"""Tiny synthetic inputs for offline historical-data ingestion tests."""

import json

import numpy as np
import pandas as pd
import pytest

from p3.data.kaggle_iv import build_kaggle_cache, iter_kaggle_days
from p3.data.minute_bars import build_minute_cache, daily_variation, infer_timezone
from p3.data.optionsdx import build_optionsdx_cache, normalize_optionsdx
from p3.data.quotes import attach_spot, normalize_quotes, short_expiry_reference
from p3.data.storage import DailyParquet, atomic_path, csv_days, write_days
from p3.data.vix import build_vix_cache


def synthetic_minutes(date="2020-01-02", *, count=390, timezone="America/Denver", step=0.0001):
    stamps = pd.date_range(date + " 09:30", periods=count, freq="min", tz="America/New_York")
    prices = 100 * np.exp(step * np.arange(count + 1))
    return pd.DataFrame({"date": stamps.tz_convert(timezone).tz_localize(None),
                         "open": prices[:-1], "close": prices[1:]})


@pytest.mark.parametrize("timezone", ["America/New_York", "America/Chicago", "America/Los_Angeles", "America/Denver"])
def test_synthetic_timezone_inference(tmp_path, timezone):
    path = tmp_path / "synthetic_minutes.csv"
    frame = pd.concat([synthetic_minutes(timezone=timezone), synthetic_minutes("2020-07-02", timezone=timezone)])
    frame.to_csv(path, index=False)
    actual, report = infer_timezone(path, chunksize=101)
    assert actual == timezone
    assert report["hypotheses"][timezone]["full_days"] == 2


def test_synthetic_rv_bipower_quarticity_and_overnight(tmp_path):
    frame = synthetic_minutes()
    row = daily_variation(frame, "America/Denver")
    n, r = 78, 0.0005
    assert row["rv"] == pytest.approx(n * r**2)
    assert row["bipower_variation"] == pytest.approx(np.pi / 2 * n * r**2)
    assert row["realized_quarticity"] == pytest.approx(n**2 / 3 * r**4)
    assert row["complete_session"] and row["five_minute_returns"] == 78
    second = synthetic_minutes("2020-01-03", count=210)
    path = tmp_path / "synthetic_minutes.csv"
    pd.concat([frame, second]).to_csv(path, index=False)
    daily, report = build_minute_cache(path, tmp_path / "daily.parquet", chunksize=103)
    assert report["half_day_candidates"] == 1
    assert report["days_below_385_bars"] == 1
    assert daily.iloc[1].five_minute_returns == 42
    assert daily.iloc[1].rv == pytest.approx(42 * r**2)
    assert daily.iloc[1].overnight_squared_return == pytest.approx((390 * 0.0001)**2)
    assert pd.isna(daily.iloc[0].overnight_squared_return)


def test_synthetic_missing_bars_not_imputed():
    frame = synthetic_minutes().drop(index=8)
    row = daily_variation(frame, "America/Denver")
    assert not row["complete_session"]
    assert np.isnan(row["rv"])
    assert row["five_minute_returns"] == 77
    assert row["rv_observed"] == pytest.approx(77 * 0.0005**2)
    truncated = daily_variation(synthetic_minutes(count=200), "America/Denver")
    assert not truncated["half_day_candidate"]
    assert np.isnan(truncated["close"])


def test_synthetic_duplicate_and_ambiguous_minutes_rejected(tmp_path):
    frame = synthetic_minutes()
    with pytest.raises(ValueError, match="increasing"):
        daily_variation(pd.concat([frame, frame.iloc[:1]]), "America/Denver")
    path = tmp_path / "synthetic_partial.csv"
    frame.iloc[:10].to_csv(path, index=False)
    with pytest.raises(ValueError, match="ambiguous"):
        infer_timezone(path)


def test_synthetic_duplicate_minutes_not_double_counted(tmp_path):
    frame = synthetic_minutes()
    repeated = pd.concat([frame, frame.iloc[:30]]).sort_values("date", kind="stable")
    row = daily_variation(repeated, "America/Denver")
    assert row["duplicate_rows_removed"] == 30
    assert row["complete_session"]
    assert row["rv"] == pytest.approx(78 * 0.0005**2)
    path = tmp_path / "synthetic_repeated.csv"
    repeated.to_csv(path, index=False)
    assert infer_timezone(path, chunksize=1)[0] == "America/Denver"
    conflict = frame.iloc[:1].copy()
    conflict["close"] = 999
    row = daily_variation(pd.concat([frame, conflict]).sort_values("date"), "America/Denver")
    assert row["conflicting_timestamps"] == 1
    assert not row["complete_session"] and np.isnan(row["rv"])


def synthetic_wide():
    return pd.DataFrame({" [QUOTE_DATE]": [" 2020-01-02", " 2020-01-03"],
                         " [EXPIRE_DATE]": [" 2020-02-02"] * 2, " [UNDERLYING_LAST]": [100, 101],
                         " [DTE]": [999, 999], " [STRIKE]": [100, 100],
                         " [C_BID]": [2, 3], " [C_ASK]": [4, 5], " [C_IV]": [" ", "0.25"],
                         " [P_BID]": [3, 2], " [P_ASK]": [5, 4], " [P_IV]": [0.3, 0.3]})


def test_synthetic_optionsdx_long_schema_and_chunk_boundary(tmp_path):
    raw = synthetic_wide()
    frame = normalize_optionsdx(raw)
    assert len(frame) == 4
    assert set(frame.option_type) == {"call", "put"}
    assert frame.dte.tolist() == [31, 30, 31, 30]
    assert frame.mid.tolist() == [3, 4, 4, 3]
    assert pd.isna(frame.vendor_iv.iloc[0])
    assert frame.open_interest.isna().all()
    path = tmp_path / "synthetic_wide.csv"
    pd.concat([raw.iloc[:1]] * 3 + [raw.iloc[1:]]).to_csv(path, index=False)
    output = tmp_path / "options.parquet"
    report = build_optionsdx_cache(path, output, chunksize=2)
    reader = DailyParquet([output])
    assert report["rows"] == 8 and report["dates"] == 2
    assert len(reader.read("2020-01-02")) == 6


def test_synthetic_kaggle_stream_ignores_mark_and_preserves_vendor(tmp_path):
    path = tmp_path / "synthetic.json"
    contract = {"date": "2020-01-02", "expiration": "2020-02-02", "strike": "100", "type": "call",
                "symbol": "SYN", "bid": "2", "ask": "4", "mark": "99", "implied_volatility": "7"}
    path.write_text(json.dumps([[contract], [dict(contract, date="2020-01-03")]]))
    observed = {pd.Timestamp("2020-01-02"): (100.0, "synthetic_observed")}
    report = build_kaggle_cache(path, tmp_path / "year.parquet", observed)
    reader = DailyParquet([tmp_path / "year.parquet"])
    first = reader.read("2020-01-02").iloc[0]
    assert first.mid == 3 and first.vendor_iv == 7 and first.spot == 100
    assert first.spot_source == "synthetic_observed"
    assert reader.read("2020-01-03").spot.isna().all()
    assert report["rows"] == report["dates"] == 2
    path.write_text(json.dumps([[contract], [contract]]))
    with pytest.raises(ValueError, match="increasing"):
        list(iter_kaggle_days(path))


def test_synthetic_spot_reference_provenance(synthetic_chain):
    raw = synthetic_chain(date="2024-01-02", expiry="2024-01-05", rate=0, dividend=0,
                          strikes=np.linspace(99, 101, 11)).drop(columns="spot")
    day = normalize_quotes(raw, source="synthetic")
    reference, dte = short_expiry_reference(day)
    assert reference == pytest.approx(100) and dte == 3
    proxy = attach_spot(day, {})
    assert proxy.spot_source.eq("short_expiry_forward_proxy").all()
    assert proxy.spot_proxy_dte.eq(3).all()
    observed = attach_spot(day, {pd.Timestamp("2024-01-02"): (101, "synthetic_observed")})
    assert observed.spot.eq(101).all()
    raw["spot"] = 102
    assert attach_spot(normalize_quotes(raw, source="synthetic"), {}).spot_source.eq("chain").all()


def test_synthetic_vix_missing_values_not_filled(tmp_path):
    path = tmp_path / "synthetic_vix.parquet"
    pd.DataFrame({"date": pd.date_range("2020-01-01", periods=3), "value": [20, np.nan, -1]}).to_parquet(path)
    output = tmp_path / "vix.parquet"
    report = build_vix_cache(path, output)
    daily = pd.read_parquet(output)
    assert daily.annualized_variance.iloc[0] == pytest.approx(0.04)
    assert report["missing_observations"] == 2


def test_atomic_cache_failure_preserves_previous_file(tmp_path):
    path = tmp_path / "cache"
    path.write_text("previous")
    with pytest.raises(RuntimeError):
        with atomic_path(path) as temporary:
            temporary.write_text("partial")
            raise RuntimeError("synthetic interruption")
    assert path.read_text() == "previous"
    assert list(tmp_path.glob("*.partial")) == []


def test_daily_parquet_recombines_noncontiguous_date_groups(tmp_path):
    frame = normalize_optionsdx(synthetic_wide())
    output = tmp_path / "quotes.parquet"
    write_days([frame.iloc[:1], frame.iloc[1:2], frame.iloc[2:3]], output)
    reader = DailyParquet([output])
    assert len(reader.read("2020-01-02")) == 2
    assert reader.dates == list(pd.to_datetime(["2020-01-02", "2020-01-03"]))


def test_csv_days_chunk_boundary(tmp_path):
    path = tmp_path / "synthetic_minutes.csv"
    pd.concat([synthetic_minutes(), synthetic_minutes("2020-01-03")]).to_csv(path, index=False)
    days = list(csv_days(path, chunksize=100))
    assert [len(day) for day in days] == [390, 390]
