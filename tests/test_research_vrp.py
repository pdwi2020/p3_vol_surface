"""Offline synthetic timing, settlement, missingness and provenance checks."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from p3.data.build import fingerprint
from p3.data.storage import write_frame, write_json
from p3.research.alignment import xnys_sessions
from p3.research.run_surfaces import _digest
from p3.research.run_vrp import run_vrp_study, verified_implied, verified_minute
from p3.research.vrp import (
    HORIZON,
    cash_equity,
    cash_summary,
    monthly_origins,
    monthly_trades,
    overnight_variance,
    settlement_dates,
    variance_premium,
    vrp_study,
)


@pytest.fixture
def synthetic_variances():
    dates = xnys_sessions("2019-12-02", "2020-06-30")
    return pd.DataFrame({"rv": 0.0001, "implied": 0.04, "overnight": 0.00002}, index=dates)


def test_synthetic_vrp_units_timing_and_overnight_sensitivity(synthetic_variances):
    frame = synthetic_variances.copy()
    frame.iloc[0, 0] = 999
    result = variance_premium(frame.rv, frame.implied, frame.overnight)
    intra = result.loc[result.realized_measure.eq("intraday")]
    inclusive = result.loc[result.realized_measure.eq("intraday_plus_overnight")]
    assert intra.iloc[0].future_realized_variance == pytest.approx(252 * 0.0001)
    assert intra.iloc[0].vrp == pytest.approx(0.04 - 252 * 0.0001)
    assert inclusive.iloc[0].vrp == pytest.approx(0.04 - 252 * 0.00012)
    assert intra.iloc[0].settlement_date == frame.index[HORIZON]
    assert intra.iloc[0].future_observations == HORIZON
    assert (intra.iloc[-HORIZON:].status == "right_censored").all()
    assert intra.iloc[-HORIZON:].vrp.isna().all()
    assert intra.iloc[-1].future_observations == 0
    assert intra.iloc[-1].settlement_date > frame.index[-1]
    selected = monthly_trades(intra)
    assert selected.iloc[0].cash_change == pytest.approx(21 / 252 * 0.04 - 21 * 0.0001)


def test_synthetic_missing_target_does_not_create_replacement_trade(synthetic_variances):
    frame = synthetic_variances
    baseline = variance_premium(frame.rv, frame.implied, frame.overnight)
    original = monthly_trades(baseline.loc[baseline.realized_measure.eq("intraday")])
    broken = frame.copy()
    broken.iloc[5, 0] = np.nan
    broken.iloc[30:80, 0] *= 100
    changed = variance_premium(broken.rv, broken.implied, broken.overnight)
    modified = monthly_trades(changed.loc[changed.realized_measure.eq("intraday")])
    pd.testing.assert_frame_equal(original[["date", "settlement_date"]], modified[["date", "settlement_date"]])
    assert modified.iloc[0].status == "missing_future_rv" and np.isnan(modified.iloc[0].cash_change)
    assert changed.iloc[0].future_observations == 20
    assert original.iloc[1].cash_change != modified.iloc[1].cash_change
    inclusive = monthly_trades(changed.loc[changed.realized_measure.eq("intraday_plus_overnight")])
    pd.testing.assert_frame_equal(modified[["date", "settlement_date"]], inclusive[["date", "settlement_date"]])


def test_synthetic_monthly_schedule_uses_first_available_nonoverlapping_origin(synthetic_variances):
    implied = synthetic_variances.implied.copy()
    implied.iloc[:3] = np.nan
    selected = monthly_origins(implied)
    assert selected[0] == implied.index[3]
    assert selected.to_period("M").is_unique
    positions = implied.index.get_indexer(selected)
    assert (np.diff(positions) >= HORIZON).all()
    prior_due = 0
    for position in positions:
        month = implied.index[position].to_period("M")
        alternatives = [i for i in range(prior_due, position + 1)
                        if implied.index[i].to_period("M") == month and pd.notna(implied.iloc[i])]
        assert position == alternatives[0]
        prior_due = position + HORIZON
    implied.iloc[-1] = 0
    assert monthly_origins(implied).equals(selected)


def test_synthetic_entry_can_reuse_previous_settlement_session():
    dates = xnys_sessions("2020-01-02", "2020-03-31")
    implied = pd.Series(np.nan, index=dates)
    implied.iloc[[0, 21]] = 0.04
    assert dates[0].month != dates[21].month
    assert monthly_origins(implied).equals(dates[[0, 21]])
    implied.iloc[:] = -1
    assert monthly_origins(implied).empty


def test_synthetic_current_missing_rv_does_not_disqualify_entry(synthetic_variances):
    frame = synthetic_variances.copy()
    frame.iloc[0, 0] = np.nan
    result = variance_premium(frame.rv, frame.implied, frame.overnight)
    selected = monthly_trades(result.loc[result.realized_measure.eq("intraday")])
    assert selected.iloc[0].date == frame.index[0] and selected.iloc[0].status == "ok"


def test_synthetic_settlement_only_equity_and_peak_drawdown(synthetic_variances):
    dates = synthetic_variances.index
    trades = pd.DataFrame({"date": dates[[0, 21, 42]], "settlement_date": dates[[21, 42, 63]],
                           "cash_change": [0.2, -0.3, 0.1]})
    path = cash_equity(trades, dates)
    assert (path.iloc[:21].cash_equity == 1).all()
    assert path.iloc[21].cash_equity == pytest.approx(1.2)
    assert path.iloc[42].cash_equity == pytest.approx(0.9)
    row = cash_summary(trades, dates)[0]
    assert row["cash_change_sum"] == pytest.approx(0)
    assert row["max_cash_drawdown"] == pytest.approx(0.3)
    assert row["max_cash_drawdown_fraction"] == pytest.approx(0.25)


def test_synthetic_missing_due_cash_propagates_but_year_windows_are_separate():
    dates = xnys_sessions("2019-12-02", "2020-03-31")
    trades = pd.DataFrame({"date": pd.to_datetime(["2019-12-02", "2020-01-02", "2020-02-03"]),
                           "settlement_date": pd.to_datetime(["2019-12-31", "2020-02-03", "2020-03-03"]),
                           "cash_change": [np.nan, -0.3, 0.1]})
    path = cash_equity(trades, dates).set_index("date")
    assert path.loc[:"2019-12-30", "cash_equity"].eq(1).all()
    assert path.loc["2019-12-31":, "cash_equity"].isna().all()
    summary = {row["period"]: row for row in cash_summary(trades, dates)}
    assert summary["full"]["status"] == "missing_payment"
    assert np.isnan(summary["full"]["cash_change_sum"]) and np.isnan(summary["full"]["max_cash_drawdown"])
    assert summary["2020"]["cash_change_sum"] == pytest.approx(-0.2)
    assert summary["2020"]["max_cash_drawdown"] == pytest.approx(0.3)


def test_synthetic_outstanding_trade_never_hits_cash_before_settlement(synthetic_variances):
    dates = synthetic_variances.index
    trades = pd.DataFrame({"date": [dates[-1]], "settlement_date": [settlement_dates(dates)[-1]],
                           "cash_change": [np.nan]})
    assert cash_equity(trades, dates).cash_equity.eq(1).all()
    summary = cash_summary(trades, dates)[0]
    assert summary["status"] == "no_settlements" and summary["outstanding_at_end"] == 1
    assert summary["missing_payments"] == 0


def test_synthetic_overnight_alignment_does_not_bridge_missing_session():
    dates = xnys_sessions("2020-01-02", "2020-01-10")
    opens = pd.Series(110., index=dates)
    closes = pd.Series(100., index=dates)
    closes.iloc[2] = np.nan
    result = overnight_variance(opens, closes)
    assert np.isnan(result.iloc[0]) and np.isnan(result.iloc[3])
    assert result.iloc[2] == pytest.approx(np.log(1.1)**2)
    assert result.iloc[4] == pytest.approx(np.log(1.1)**2)
    opens.iloc[4] = 0
    assert np.isnan(overnight_variance(opens, closes).iloc[4])


@pytest.mark.parametrize("invalid", ["compressed", "mismatch", "duplicate"])
def test_synthetic_input_index_guards(synthetic_variances, invalid):
    frame = synthetic_variances
    if invalid == "compressed":
        frame = frame.drop(frame.index[2])
    elif invalid == "duplicate":
        frame = pd.concat([frame.iloc[:1], frame])
    overnight = frame.overnight.iloc[1:] if invalid == "mismatch" else frame.overnight
    with pytest.raises(ValueError):
        variance_premium(frame.rv, frame.implied, overnight)


def synthetic_sources():
    dates = xnys_sessions("2019-12-02", "2020-06-30")
    minute = pd.DataFrame({"date": dates, "open": 100., "close": 100., "rv": 0.0001,
                           "complete_session": True, "half_day_candidate": False})
    vix = pd.DataFrame({"date": dates, "vix": 20.})
    spy = pd.DataFrame({"date": dates, "observed_variance": 0.05})
    return minute, vix, spy


def test_synthetic_study_paired_origins_missing_sessions_and_half_days():
    minute, vix, spy = synthetic_sources()
    minute.loc[0, "half_day_candidate"] = True
    minute.loc[25, "complete_session"] = False
    minute.loc[25, "rv"] = 999  # A partial-session diagnostic must not become primary RV.
    minute = minute.drop(index=40)
    non_session = minute.iloc[:1].assign(date=pd.Timestamp("2019-12-07"))
    minute = pd.concat([minute, non_session]).sort_values("date")
    spy.loc[::2, "observed_variance"] = np.nan
    tables = vrp_study(minute, vix, spy, start="2019-12-02", end="2020-06-30")
    daily = tables["daily"]
    assert len(daily) == 4 * len(xnys_sessions("2019-12-02", "2020-06-30"))
    assert tables["excluded_dates"].exclusion_reason.eq("non_session").any()
    primary = daily.loc[daily.implied_source.eq("VIX") & daily.realized_measure.eq("intraday")]
    assert primary.iloc[0].vrp == pytest.approx(0.04 - 252 * 0.0001)
    assert primary.iloc[24].status == "missing_future_rv"
    assert primary.iloc[39].status == "missing_future_rv"
    paired = tables["summary"].query("kind == 'vrp_distribution' and scope == 'paired_implied' and period == 'full'")
    assert paired.groupby("realized_measure").available.nunique().eq(1).all()
    assert paired.loc[paired.implied_source.eq("SPY_IV30_observed"), "vrp_mean"].iloc[0] == pytest.approx(0.05 - 0.0252)


@pytest.fixture
def synthetic_vrp_cache(base_config, tmp_path, monkeypatch):
    config = base_config
    config.paths.data_dir = tmp_path / "synthetic_input"
    minute, vix, _ = synthetic_sources()
    root = Path(__file__).parents[1] / "src" / "p3" / "data"
    keys = {}
    for name, frame, filename, module in (
        ("minute_bars", minute, "spy_1min_2008_2021_cleaned.csv", "minute_bars.py"),
        ("vix", vix, "VIXCLS.parquet", "vix.py"),
    ):
        source = config.paths.data_dir / "real" / filename
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("synthetic source fingerprint fixture\n")
        output = config.paths.cache_dir / name / "daily.parquet"
        write_frame(frame, output)
        key = {"inputs": [fingerprint(source)], "settings": None,
               "code": {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in ("storage.py", module)}}
        manifest = output.with_suffix(".manifest.json")
        write_json({"output": fingerprint(output), "key": key}, manifest)
        keys[name] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    monkeypatch.setattr("p3.research.run_vrp._expected_implied_years", lambda config: {"synthetic": 1})
    dates = xnys_sessions("2019-01-01", "2024-12-31")
    labels = dates.strftime("%Y-%m-%d").tolist()
    key = {"dates": labels, "full_sample": True, "years": {"synthetic": 1},
           "vix_manifest_sha256": keys["vix"], "surface_checksums": dict.fromkeys(labels, "a" * 64)}
    run_id = _digest(key)
    output = config.paths.cache_dir / "research" / "implied_variance" / "runs" / run_id
    write_frame(pd.DataFrame({"date": dates, "observed_variance": 0.05}), output / "daily.parquet")
    write_frame(pd.DataFrame({"source": ["synthetic"]}), output / "expiries.parquet")
    pd.DataFrame({"source": ["synthetic"]}).to_csv(output / "implied_var_vs_vix.csv", index=False)
    write_json({"key": key, "result": {"status": "complete"}, "outputs": {
        name: fingerprint(output / name) for name in ("daily.parquet", "expiries.parquet", "implied_var_vs_vix.csv")}},
        output / "manifest.json")
    return config, run_id, keys["vix"]


def test_synthetic_runner_resumes_and_does_not_publish_partial(synthetic_vrp_cache):
    config, run_id, _ = synthetic_vrp_cache
    kwargs = {"start": "2019-12-02", "end": "2020-06-30", "implied_run": run_id}
    first = run_vrp_study(config, **kwargs)
    assert not first["cached"] and first["status"] == "partial"
    resumed = run_vrp_study(config, **kwargs)
    assert resumed["cached"] and resumed["run_id"] == first["run_id"]
    assert not (config.paths.results_dir / "published" / "vrp.csv").exists()
    path = config.paths.cache_dir / "research" / "vrp" / "runs" / first["run_id"] / "trades.parquet"
    original = pd.read_parquet(path)
    write_frame(original.iloc[:0], path)
    rebuilt = run_vrp_study(config, **kwargs)
    assert not rebuilt["cached"]
    pd.testing.assert_frame_equal(pd.read_parquet(path), original)


def test_synthetic_input_manifest_rejects_stale_sources_and_outputs(synthetic_vrp_cache):
    config, run_id, vix_key = synthetic_vrp_cache
    _, provenance = verified_implied(config, vix_key, run_id=run_id)
    assert provenance["run_id"] == run_id
    source = config.paths.data_dir / "real" / "spy_1min_2008_2021_cleaned.csv"
    source.write_text("changed synthetic source fingerprint fixture\n")
    with pytest.raises(ValueError, match="Minute cache"):
        verified_minute(config)
    output = config.paths.cache_dir / "research" / "implied_variance" / "runs" / run_id / "daily.parquet"
    write_frame(pd.DataFrame({"date": pd.to_datetime(["2019-01-02"]), "observed_variance": [99.]}), output)
    with pytest.raises(ValueError, match="compatible complete"):
        verified_implied(config, vix_key, run_id=run_id)


def test_synthetic_implied_input_requires_full_compatible_key(synthetic_vrp_cache, monkeypatch):
    config, run_id, vix_key = synthetic_vrp_cache
    with pytest.raises(ValueError, match="64-character"):
        verified_implied(config, vix_key, run_id="../synthetic")
    monkeypatch.setattr("p3.research.run_vrp._expected_implied_years", lambda config: {"synthetic": 2})
    with pytest.raises(ValueError, match="compatible complete"):
        verified_implied(config, vix_key, run_id=run_id)
    monkeypatch.setattr("p3.research.run_vrp._expected_implied_years", lambda config: {"synthetic": 1})
    path = config.paths.cache_dir / "research" / "implied_variance" / "runs" / run_id / "manifest.json"
    saved = json.loads(path.read_text())
    saved["result"]["status"] = "partial"
    write_json(saved, path)
    with pytest.raises(ValueError, match="compatible complete"):
        verified_implied(config, vix_key, run_id=run_id)


def test_vrp_runner_refuses_partial_publication_before_writes(base_config):
    with pytest.raises(ValueError, match="cannot publish"):
        run_vrp_study(base_config, end="2020-01-01", publish=True)
    assert not base_config.paths.cache_dir.exists()
