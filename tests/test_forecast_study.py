"""Offline synthetic panels, common-sample tables and checkpoint recovery."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from p3.data.storage import write_json
from p3.research.alignment import future_mean, xnys_sessions
from p3.research.forecast_study import (
    GROUPS,
    HORIZONS,
    decode_forecasts,
    encode_forecasts,
    fit_regressions,
    forecast_comparison,
    forecast_summary,
    prepare_forecast_data,
    validate_forecasts,
)
from p3.research.forecasts import garch_forecasts, regression_forecasts
from p3.research.run_forecasts import run_forecast_study
from p3.research.run_surfaces import _numeric_json


@pytest.fixture
def synthetic_forecast_sources():
    dates = xnys_sessions("2017-01-03", "2021-05-06")
    rng = np.random.default_rng(71)
    rv = np.exp(rng.normal(-9, 0.4, len(dates)))
    minute = pd.DataFrame({"date": dates, "close": 100 * np.exp(np.cumsum(rng.normal(0, .01, len(dates)))),
                           "rv": rv, "realized_quarticity": 3 * rv**2,
                           "complete_session": True, "half_day_candidate": False})
    vix = pd.DataFrame({"date": dates, "vix": 100 * np.sqrt(252 * rv)})
    implied = pd.DataFrame({"date": dates, "observed_variance": 252 * rv})
    return minute, vix, implied


@pytest.fixture
def synthetic_forecast_panel(synthetic_forecast_sources, monkeypatch):
    def synthetic_fit(self, returns):
        return SimpleNamespace(fit_success_=True, fit_message_="synthetic fit",
                               forecast=lambda h: np.full(h, float(returns.var())))

    monkeypatch.setattr("p3.research.forecasts.GARCH11.fit", synthetic_fit)
    data, _ = prepare_forecast_data(*synthetic_forecast_sources)
    origins = xnys_sessions("2020-06-01", "2020-06-03")
    forecasts = pd.concat([fit_regressions(data, origins),
                           garch_forecasts(data.returns, data.rv, origins=origins)], ignore_index=True)
    return data, origins, forecasts


def test_synthetic_panel_masks_partial_rv_but_retains_gaps_and_half_days(synthetic_forecast_sources):
    minute, vix, implied = synthetic_forecast_sources
    missing = minute.loc[40, "date"]
    partial = minute.loc[25, "date"]
    minute.loc[0, "half_day_candidate"] = True
    minute.loc[25, ["rv", "realized_quarticity"]] = 999
    minute.loc[25, "complete_session"] = False
    minute = minute.drop(index=40)
    non_session = minute.iloc[:1].assign(date=pd.Timestamp("2017-01-07"))
    minute = pd.concat([minute, non_session]).sort_values("date")
    data, excluded = prepare_forecast_data(minute, vix, implied)
    assert len(data) == len(xnys_sessions("2008-01-22", "2021-05-06"))
    assert data.loc[partial, ["rv", "rq"]].isna().all()
    assert data.loc[missing, ["rv", "rq", "close", "returns"]].isna().all()
    assert not data.loc[missing, "minute_source_present"]
    position = data.index.get_loc(missing)
    assert np.isnan(data.returns.iloc[position + 1])
    assert np.isfinite(data.returns.iloc[position + 2])
    assert data.loc["2017-01-03", "half_day_candidate"]
    assert np.isfinite(data.loc["2017-01-03", "rv"])
    assert excluded.loc[excluded.date.eq("2017-01-07"), "exclusion_reason"].tolist() == ["non_session"]


def test_synthetic_batch_matches_direct_regressions_and_future_changes(synthetic_forecast_panel):
    data, origins, forecasts = synthetic_forecast_panel
    validate_forecasts(data, forecasts, origins)
    assert len(forecasts) == 3 * 5 * len(origins)
    for model in ("HAR-RV", "HARQ", "HAR+VIX", "HAR+SPY-IV30"):
        expected = regression_forecasts(data.rv, 5, model, rq=data.rq, vix=data.vix,
                                        spy_iv30=data.spy_iv30, origins=origins)
        selected = forecasts.loc[forecasts.model.eq(model) & forecasts.horizon.eq(5)]
        np.testing.assert_array_equal(selected.forecast, expected.forecast)
    changed = data.copy()
    changed.loc[changed.index > origins[0], ["rv", "rq", "vix", "spy_iv30"]] *= 100
    changed_result = fit_regressions(changed, origins[:1])
    original = forecasts.loc[forecasts.date.eq(origins[0]) & forecasts.model.ne("GARCH")]
    np.testing.assert_array_equal(changed_result.forecast, original.forecast)
    assert (changed_result.actual.to_numpy() != original.actual.to_numpy()).all()


def test_synthetic_checkpoint_roundtrip_preserves_float_precision(synthetic_forecast_panel):
    data, origins, forecasts = synthetic_forecast_panel
    forecasts.loc[0, "forecast"] = 1.2345678901234567e-12
    records = json.loads(json.dumps(_numeric_json(encode_forecasts(forecasts)), allow_nan=False))
    recovered = decode_forecasts(records)
    np.testing.assert_array_equal(recovered.forecast, forecasts.forecast)
    np.testing.assert_array_equal(recovered.actual, forecasts.actual)
    assert recovered.date.equals(forecasts.date)
    assert recovered.last_label_session.equals(forecasts.last_label_session)
    assert recovered.training_start.equals(forecasts.training_start)
    validate_forecasts(data, recovered, origins)


@pytest.mark.parametrize("corruption", ["duplicate", "missing", "unexpected_model", "wrong_horizon",
                                        "failed_forecast", "negative_forecast", "wrong_target",
                                        "future_label", "too_few_training"])
def test_synthetic_validation_rejects_corrupt_forecasts(synthetic_forecast_panel, corruption):
    data, origins, forecasts = synthetic_forecast_panel
    changed = forecasts.copy()
    if corruption == "duplicate":
        changed = pd.concat([changed, changed.iloc[:1]], ignore_index=True)
    elif corruption == "missing":
        changed = changed.iloc[1:]
    else:
        column, value = {"unexpected_model": ("model", "synthetic-unregistered"),
                         "wrong_horizon": ("horizon", 2), "failed_forecast": ("status", "fit_failed"),
                         "negative_forecast": ("forecast", -1), "wrong_target": ("actual", 99),
                         "future_label": ("last_label_session", origins[-1] + pd.Timedelta(days=1)),
                         "too_few_training": ("training_n", 251)}[corruption]
        changed.loc[0, column] = value
    with pytest.raises(ValueError):
        validate_forecasts(data, changed, origins)


def test_synthetic_comparison_groups_use_distinct_common_masks(synthetic_forecast_panel):
    data, origins, forecasts = synthetic_forecast_panel
    forecasts.loc[forecasts.model.eq("HAR+VIX") & forecasts.date.eq(origins[0]), "forecast"] = np.nan
    forecasts.loc[forecasts.model.eq("HAR+SPY-IV30"), "forecast"] = np.nan
    reports = {group: forecast_comparison(data, forecasts, origins, group, 5, "mse") for group in GROUPS}
    assert reports["longer_three_model"]["n_common"] == 3
    primary = reports["primary_four_model"]
    assert primary["n_common"] == 2
    assert primary["availability"]["HAR-RV"] == 3
    assert primary["availability"]["HAR+VIX"] == 2
    assert {pair["n"] for pair in primary["pairwise"]} == {2}
    actual = future_mean(data.rv, 5).reindex(origins[1:])
    har = forecasts.loc[forecasts.model.eq("HAR-RV") & forecasts.horizon.eq(5)].set_index("date").forecast
    assert primary["mean_loss"]["HAR-RV"] == pytest.approx(((actual - har.reindex(actual.index))**2).mean())
    secondary = reports["secondary_spy"]
    assert secondary["n_common"] == 0 and secondary["mcs"]["status"] == "insufficient_sample"
    summary = forecast_summary(forecasts, list(reports.items()))
    assert summary.loc[summary.kind.eq("mcs"), "included"].isna().all()
    secondary_losses = summary.loc[summary.kind.eq("common_loss") & summary.group.eq("secondary_spy")]
    assert secondary_losses.mean_loss.isna().all()
    assert secondary_losses.status.eq("no_common_origins").all()


def test_synthetic_secondary_empty_pre_2019_window(synthetic_forecast_sources, monkeypatch):
    data, _ = prepare_forecast_data(*synthetic_forecast_sources)
    origins = xnys_sessions("2018-06-01", "2018-06-05")
    regressions = fit_regressions(data, origins)
    assert "HAR+SPY-IV30" not in set(regressions.model)
    report = forecast_comparison(data, regressions, origins, "secondary_spy", 22, "qlike")
    assert report["n_common"] == report["mcs"]["n"] == 0
    assert set(report["availability"].values()) == {0}


def test_synthetic_sparse_spy_predictor_cannot_lower_training_minimum(synthetic_forecast_sources):
    minute, vix, implied = synthetic_forecast_sources
    implied.loc[implied.index[:-218], "observed_variance"] = np.nan
    data, _ = prepare_forecast_data(minute, vix, implied)
    result = fit_regressions(data, data.index[-3:])
    secondary = result.loc[result.model.eq("HAR+SPY-IV30")]
    assert secondary.status.eq("insufficient_training").all()
    assert secondary.training_n.max() == 217
    assert secondary.forecast.isna().all()


@pytest.fixture
def synthetic_forecast_runner(synthetic_forecast_sources, base_config, monkeypatch):
    minute, vix, implied = synthetic_forecast_sources
    config = base_config
    config.paths.data_dir = config.paths.cache_dir.parent / "synthetic_input"
    monkeypatch.setattr("p3.research.run_forecasts.verified_minute", lambda config: (minute, "synthetic-minute"))
    monkeypatch.setattr("p3.research.run_forecasts.verified_vix", lambda config: (vix, "synthetic-vix"))
    monkeypatch.setattr("p3.research.run_forecasts.verified_implied",
                        lambda config, key, run_id=None: (implied, {"run_id": "synthetic-implied"}))
    calls = []

    def synthetic_fit(self, returns):
        calls.append(returns.index[-1])
        return SimpleNamespace(fit_success_=True, fit_message_="synthetic fit",
                               forecast=lambda h: np.full(h, float(returns.var())))

    monkeypatch.setattr("p3.research.forecasts.GARCH11.fit", synthetic_fit)
    return config, calls


def test_synthetic_runner_reuses_daily_fits_and_repairs_corrupt_checkpoint(synthetic_forecast_runner):
    config, calls = synthetic_forecast_runner
    kwargs = {"start": "2021-05-03", "limit": 3}
    first = run_forecast_study(config, **kwargs)
    assert first["status"] == "partial" and first["cached_origins"] == 0
    assert len(calls) == 3 and first["forecast_rows"] == 45
    base = config.paths.cache_dir / "research" / "forecasts"
    destination = base / "runs" / first["run_id"]
    original = pd.read_parquet(destination / "forecasts.parquet")
    original_summary = (destination / "horserace.csv").read_bytes()
    actual = original.loc[original.horizon.eq(22), "actual"]
    assert actual.isna().all()  # Forecasts are retained beyond scorable target coverage.
    resumed = run_forecast_study(config, **kwargs)
    assert resumed["cached_origins"] == 3 and len(calls) == 3
    assert resumed["run_id"] == first["run_id"]
    pd.testing.assert_frame_equal(pd.read_parquet(destination / "forecasts.parquet"), original)
    assert (destination / "horserace.csv").read_bytes() == original_summary
    checkpoint = next((base / "checkpoints").glob("*/2021-05-04.json"))
    saved = json.loads(checkpoint.read_text())
    saved["report"]["forecasts"][0]["forecast"] = 99
    write_json(saved, checkpoint)
    inference = destination / "inference" / "primary_four_model-1-mse-floored.json"
    saved_inference = json.loads(inference.read_text())
    saved_inference["report"]["n_common"] = 999
    write_json(saved_inference, inference)
    repaired = run_forecast_study(config, **kwargs)
    assert repaired["cached_origins"] == 2 and len(calls) == 4
    assert calls[-1] == pd.Timestamp("2021-05-04")
    assert repaired["run_id"] == first["run_id"]
    assert json.loads(inference.read_text())["report"]["n_common"] == 3
    pd.testing.assert_frame_equal(pd.read_parquet(destination / "forecasts.parquet"), original)
    assert (destination / "horserace.csv").read_bytes() == original_summary
    assert not (config.paths.results_dir / "published" / "horserace.csv").exists()


def test_synthetic_runner_overlapping_intervals_reuse_only_matching_inputs(synthetic_forecast_runner, monkeypatch):
    config, calls = synthetic_forecast_runner
    first = run_forecast_study(config, start="2021-05-03", limit=2)
    expanded = run_forecast_study(config, start="2021-04-30", limit=4)
    assert expanded["cached_origins"] == 2 and len(calls) == 4
    assert expanded["run_id"] != first["run_id"]
    from p3.research import run_forecasts

    original_source = run_forecasts.verified_minute
    monkeypatch.setattr(run_forecasts, "verified_minute",
                        lambda config: (original_source(config)[0], "synthetic-changed-source"))
    changed = run_forecast_study(config, start="2021-05-03", limit=2)
    assert changed["cached_origins"] == 0 and len(calls) == 6
    assert changed["run_id"] != first["run_id"]


@pytest.mark.parametrize("arguments", [{"start": "2009-12-31"}, {"end": "2021-05-07"},
                                       {"start": "2020-01-04", "end": "2020-01-05"}, {"limit": 0},
                                       {"limit": 1, "publish": True}])
def test_forecast_runner_refuses_invalid_or_partial_publication_before_writes(base_config, arguments):
    with pytest.raises(ValueError):
        run_forecast_study(base_config, **arguments)
    assert not base_config.paths.cache_dir.exists()


def test_synthetic_availability_reports_floor_counts(synthetic_forecast_panel):
    _, _, forecasts = synthetic_forecast_panel
    forecasts.loc[0, "floored"] = True
    summary = forecast_summary(forecasts, [])
    availability = summary.loc[summary.kind.eq("model_availability")]
    assert len(availability) == 5 * len(HORIZONS)
    assert availability.floored_count.sum() == 1
    assert availability.forecast_count.eq(3).all()
