"""Offline tests using synthetic daily observations on exchange sessions."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from p3.forecast_horserace import garch_h_step
from p3.garch import GARCH11
from p3.research.alignment import align_daily, future_mean, require_sessions, session_returns, xnys_sessions
from p3.research.forecasts import (
    FORECAST_FLOOR,
    MONTHLY_MIN_PERIODS,
    MONTHLY_WINDOW,
    WEEKLY_MIN_PERIODS,
    WEEKLY_WINDOW,
    garch_forecasts,
    har_features,
    regression_forecasts,
)


@pytest.fixture
def synthetic_daily():
    sessions = xnys_sessions("2009-01-01", "2012-12-31")
    rng = np.random.default_rng(41)
    rv = pd.Series(np.exp(rng.normal(-9, 0.3, len(sessions))), index=sessions, name="rv")
    return pd.DataFrame(
        {
            "rv": rv,
            "rq": 3.0 * rv**2,
            "vix": np.sqrt(rv * 252) * 100,
            "spy_iv30": rv * 252,
            "returns": rng.normal(0, 0.01, len(rv)),
        }
    )


def test_alignment_keeps_missing_sessions_and_flags_non_sessions():
    source = pd.DataFrame(
        {"rv": [1.0, 2.0, 3.0, 4.0]}, index=pd.to_datetime(["2022-06-16", "2022-06-17", "2022-06-20", "2022-06-22"])
    )
    result = align_daily(source, "2022-06-17", "2022-06-22")
    assert result.data.index.tolist() == list(pd.to_datetime(["2022-06-17", "2022-06-21", "2022-06-22"]))
    assert np.isnan(result.data.loc["2022-06-21", "rv"])
    assert result.excluded["exclusion_reason"].tolist() == ["outside_window", "non_session"]
    assert result.calendar_version


def test_calendar_handles_special_closures_half_days_and_empty_intervals():
    sessions = xnys_sessions("2012-10-26", "2012-10-31")
    assert sessions.tolist() == list(pd.to_datetime(["2012-10-26", "2012-10-31"]))
    assert pd.Timestamp("2022-11-25") in xnys_sessions("2022-11-24", "2022-11-25")
    assert xnys_sessions("2022-12-24", "2022-12-26").empty
    assert len(xnys_sessions("2022-11-25", "2022-11-25")) == 1


@pytest.mark.parametrize("kind", ["duplicate", "unsorted", "timezone", "intraday", "nat", "compressed", "holiday"])
def test_rejects_invalid_analysis_indices(kind):
    dates = xnys_sessions("2022-06-15", "2022-06-24")
    cases = {
        "duplicate": dates.insert(0, dates[0]),
        "unsorted": dates[::-1],
        "timezone": dates.tz_localize("UTC"),
        "intraday": dates + pd.Timedelta(hours=1),
        "nat": dates.insert(0, pd.NaT),
        "compressed": dates.delete(1),
        "holiday": pd.date_range("2022-06-19", "2022-06-21"),
    }
    with pytest.raises(ValueError):
        require_sessions(cases[kind])


@pytest.mark.parametrize("horizon", [1, 5, 22])
def test_future_target_exact_alignment_and_gap_propagation(synthetic_daily, horizon):
    rv = synthetic_daily.rv.iloc[:100].copy()
    target = future_mean(rv, horizon)
    assert target.iloc[0] == pytest.approx(rv.iloc[1 : horizon + 1].mean())
    assert target.iloc[-horizon:].isna().all()
    rv.iloc[50] = np.nan
    missing_target = future_mean(rv, horizon)
    assert missing_target.iloc[50 - horizon : 50].isna().all()
    assert pd.notna(missing_target.iloc[50])  # The origin itself is not in its forward target.


@pytest.mark.parametrize("horizon", [0, -1, 1.5, True])
def test_future_target_rejects_invalid_horizons(synthetic_daily, horizon):
    with pytest.raises(ValueError):
        future_mean(synthetic_daily.rv, horizon)


def test_session_returns_do_not_bridge_a_missing_close():
    sessions = xnys_sessions("2022-06-15", "2022-06-24")
    close = pd.Series([100, 110, np.nan, 121, 133.1, 146.41, 161.051], index=sessions)
    returns = session_returns(close)
    assert returns.iloc[:1].isna().all()
    assert returns.iloc[1] == pytest.approx(np.log(1.1))
    assert returns.iloc[2:4].isna().all()
    assert returns.iloc[4] == pytest.approx(np.log(1.1))


def test_harq_and_implied_variance_features_have_registered_units(synthetic_daily):
    data = synthetic_daily
    features = har_features(data.rv, "HARQ", rq=data.rq)
    first_monthly = MONTHLY_MIN_PERIODS - 1
    assert features.iloc[:first_monthly].rv_monthly.isna().all()
    assert features.iloc[first_monthly].rv_monthly == pytest.approx(data.rv.iloc[:MONTHLY_MIN_PERIODS].mean())
    row = features.iloc[30]
    assert row.rv_daily == data.rv.iloc[30]
    assert row.rv_weekly == pytest.approx(data.rv.iloc[26:31].mean())
    assert row.rv_monthly == pytest.approx(data.rv.iloc[9:31].mean())
    assert row.rq_interaction == pytest.approx(data.rv.iloc[30] * np.sqrt(data.rq.iloc[30]))
    assert har_features(data.rv, "HAR+VIX", vix=data.vix).iloc[30, -1] == pytest.approx(data.rv.iloc[30])
    assert har_features(data.rv, "HAR+SPY-IV30", spy_iv30=data.spy_iv30).iloc[30, -1] == data.rv.iloc[30]
    # A bounded number of missing sessions no longer voids a whole lag average.
    rv = data.rv.copy()
    rv.iloc[25] = np.nan
    broken = har_features(rv)
    assert np.isnan(broken.iloc[25].rv_daily)
    assert broken.iloc[25:47].rv_monthly.notna().all()
    assert broken.iloc[25:30].rv_weekly.notna().all()
    tolerated = MONTHLY_WINDOW - MONTHLY_MIN_PERIODS
    missing = data.rv.copy()
    missing.iloc[30 : 30 + tolerated] = np.nan
    assert har_features(missing).iloc[30 + MONTHLY_WINDOW - 1].rv_monthly == pytest.approx(
        missing.iloc[30 : 30 + MONTHLY_WINDOW].mean())
    missing.iloc[30 + tolerated] = np.nan
    assert np.isnan(har_features(missing).iloc[30 + MONTHLY_WINDOW - 1].rv_monthly)
    sparse = data.rv.copy()
    sparse.iloc[40 : 40 + (WEEKLY_WINDOW - WEEKLY_MIN_PERIODS)] = np.nan
    assert pd.notna(har_features(sparse).iloc[40 + WEEKLY_WINDOW - 1].rv_weekly)
    sparse.iloc[40 + (WEEKLY_WINDOW - WEEKLY_MIN_PERIODS)] = np.nan
    assert np.isnan(har_features(sparse).iloc[40 + WEEKLY_WINDOW - 1].rv_weekly)


def test_predictors_reject_mismatched_dates_and_invalid_observations(synthetic_daily):
    data = synthetic_daily.copy()
    with pytest.raises(ValueError, match="identical"):
        har_features(data.rv, "HARQ", rq=data.rq.iloc[1:])
    data.loc[data.index[30], "rq"] = -1
    assert np.isnan(har_features(data.rv, "HARQ", rq=data.rq).iloc[30, -1])
    with pytest.raises(ValueError, match="Unknown"):
        har_features(data.rv, "HARQ-F")


@pytest.mark.parametrize("horizon", [1, 5, 22])
@pytest.mark.parametrize("model", ["HAR-RV", "HARQ", "HAR+VIX", "HAR+SPY-IV30"])
def test_future_changes_cannot_change_current_forecast(synthetic_daily, horizon, model):
    data = synthetic_daily.copy()
    origin = data.index[400:401]
    kwargs = dict(horizon=horizon, model=model, origins=origin)
    baseline = regression_forecasts(data.rv, rq=data.rq, vix=data.vix, spy_iv30=data.spy_iv30, **kwargs).iloc[0]
    data.iloc[401:] *= 1000
    changed = regression_forecasts(data.rv, rq=data.rq, vix=data.vix, spy_iv30=data.spy_iv30, **kwargs).iloc[0]
    assert baseline.status == changed.status == "ok"
    assert baseline.forecast == changed.forecast
    assert baseline.actual != changed.actual
    assert baseline.last_label_session == origin[0]
    assert baseline.last_training_origin == data.index[400 - horizon]
    assert baseline.training_n == 400 - horizon - (MONTHLY_MIN_PERIODS - 1) + 1


def test_ols_matches_direct_training_fit(synthetic_daily):
    data = synthetic_daily
    horizon, position = 5, 400
    result = regression_forecasts(
        data.rv, horizon, "HARQ", rq=data.rq, origins=data.index[position : position + 1]
    ).iloc[0]
    features = har_features(data.rv, "HARQ", rq=data.rq)
    start = MONTHLY_MIN_PERIODS - 1
    x = features.iloc[start : position - horizon + 1].to_numpy()
    y = future_mean(data.rv, horizon).iloc[start : position - horizon + 1].to_numpy()
    design = np.column_stack([np.ones(len(x)), x])
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    expected = np.r_[1.0, features.iloc[position].to_numpy()] @ coefficients
    assert result.forecast == pytest.approx(expected, rel=1e-8)
    assert result.fit_rank == 5


def test_late_vix_history_does_not_get_backfilled(synthetic_daily):
    data = synthetic_daily.copy()
    data.loc[data.index < "2010-01-01", "vix"] = np.nan
    vix_start = data.index.get_indexer([pd.Timestamp("2010-01-04")])[0]
    origin_positions = [vix_start + 255, vix_start + 256]
    result = regression_forecasts(data.rv, 5, "HAR+VIX", vix=data.vix, origins=data.index[origin_positions])
    assert result.training_n.tolist() == [251, 252]
    assert result.status.tolist() == ["insufficient_training", "ok"]


def test_forecast_floor_and_end_of_sample_target(synthetic_daily, monkeypatch):
    data = synthetic_daily
    monkeypatch.setattr("p3.research.forecasts._scaled_ols", lambda *args: (-1e-5, 4))
    result = regression_forecasts(data.rv, 22, origins=data.index[-1:]).iloc[0]
    assert result.status == "ok" and result.floored
    assert result.raw_forecast == -1e-5 and result.forecast == FORECAST_FLOOR
    assert np.isnan(result.actual)


def test_garch_uses_latest_shock_and_wrapper_preserves_annual_units(monkeypatch):
    fitted = GARCH11()
    fitted.omega_, fitted.alpha_, fitted.beta_ = 1e-6, 0.1, 0.85
    fitted.conditional_variance_ = np.array([1e-4])
    fitted.eps_ = np.array([0.04])
    fitted._fitted = fitted.fit_success_ = True
    first = 1e-6 + 0.1 * 0.04**2 + 0.85 * 1e-4
    expected = np.array([first, 1e-6 + 0.95 * first])
    np.testing.assert_allclose(fitted.forecast(2), expected, rtol=1e-13)
    monkeypatch.setattr(GARCH11, "fit", lambda self, returns: fitted)
    annual, metadata = garch_h_step(pd.Series([0.01] * 30), 2)
    assert annual == pytest.approx(252 * expected.mean())
    assert metadata["forecast_path"] == pytest.approx(252 * expected)


def test_garch_research_excludes_failed_fits_and_breaks_at_gaps(synthetic_daily, monkeypatch):
    data = synthetic_daily.copy()
    data.loc[data.index[300], "returns"] = np.nan
    seen = []

    def synthetic_fit(self, returns):
        seen.append(returns.copy())
        return SimpleNamespace(fit_success_=True, forecast=lambda h: np.arange(1, h + 1) * 1e-4)

    monkeypatch.setattr(GARCH11, "fit", synthetic_fit)
    result = garch_forecasts(data.returns, data.rv, origins=data.index[[551, 552]])
    assert result.training_n.tolist() == [251] * 3 + [252] * 3
    assert result.status.tolist() == ["insufficient_training"] * 3 + ["ok"] * 3
    assert seen[0].index[0] == data.index[301] and seen[0].index[-1] == data.index[552]
    assert result.iloc[3].forecast == pytest.approx(1e-4)
    assert result.iloc[4].forecast == pytest.approx(3e-4)
    data.iloc[553:] *= 1000
    perturbed = garch_forecasts(data.returns, data.rv, origins=data.index[552:553])
    np.testing.assert_array_equal(perturbed.forecast, result.forecast.iloc[3:])
    monkeypatch.setattr(GARCH11, "fit", lambda *args: SimpleNamespace(fit_success_=False))
    failed = garch_forecasts(data.returns, data.rv, origins=data.index[552:553])
    assert (failed.status == "fit_failed").all() and failed.forecast.isna().all()


def test_garch_optimizer_failure_is_visible(synthetic_daily, monkeypatch):
    def failed_minimize(function, x0, **kwargs):
        return SimpleNamespace(success=False, x=x0, fun=function(x0), message="synthetic failure")

    monkeypatch.setattr("p3.garch.minimize", failed_minimize)
    model = GARCH11().fit(synthetic_daily.returns.iloc[:300])
    assert model.fit_success_ is False
    assert model.fit_message_ == "synthetic failure"
    assert np.isfinite(model.forecast(1)).all()  # Legacy fallback stays explicitly marked.


def test_garch_research_real_optimizer_on_synthetic_returns(synthetic_daily):
    data = synthetic_daily
    result = garch_forecasts(data.returns, data.rv, origins=data.index[400:401])
    assert result.status.tolist() == ["ok"] * 3
    assert (result.forecast > 0).all() and (result.forecast < 0.01).all()
    assert result.fit_message.notna().all()


def test_missing_current_predictor_and_empty_origins(synthetic_daily):
    data = synthetic_daily.copy()
    data.loc[data.index[400], "rv"] = np.inf
    result = regression_forecasts(data.rv, 5, origins=data.index[400:401]).iloc[0]
    assert result.status == "missing_predictors" and np.isnan(result.forecast)
    assert regression_forecasts(data.rv, 5, origins=data.index[:0]).empty
    assert garch_forecasts(data.returns, data.rv, origins=data.index[:0]).empty


def test_insanity_filter_replaces_out_of_range_forecasts_with_the_training_mean(synthetic_daily):
    """A negative fitted variance must not survive as a 1e-12 forecast."""
    data = synthetic_daily.copy()
    # Drive HARQ's interaction term far outside its training support so the
    # unconstrained fit extrapolates to a negative variance at this origin.
    position = 500
    data.iloc[position, data.columns.get_loc("rq")] *= 1e6
    origin = data.index[position : position + 1]
    row = regression_forecasts(data.rv, 1, "HARQ", rq=data.rq, origins=origin).iloc[0]
    assert row.status == "ok"
    assert row.raw_forecast < 0
    assert row.floored and row.forecast == FORECAST_FLOOR
    assert row.insanity_filtered
    # The replacement is the mean of exactly the labels the fit could train on.
    features = har_features(data.rv, "HARQ", rq=data.rq)
    target = future_mean(data.rv, 1)
    complete = np.isfinite(features.to_numpy()).all(axis=1) & np.isfinite(target.to_numpy())
    labels = target.to_numpy()[: position][complete[: position]]
    assert row.training_n == len(labels)
    assert row.forecast_filtered == pytest.approx(labels.mean(), rel=1e-9)
    assert row.forecast_filtered > row.forecast
    assert labels.min() <= row.forecast_filtered <= labels.max()


def test_in_range_forecasts_are_left_untouched_by_the_filter(synthetic_daily):
    data = synthetic_daily
    rows = regression_forecasts(data.rv, 5, "HAR-RV", origins=data.index[400:420])
    successful = rows.loc[rows.status.eq("ok")]
    assert len(successful) == 20
    assert not successful.insanity_filtered.any()
    assert not successful.floored.any()
    assert np.allclose(successful.forecast, successful.forecast_filtered)
    assert np.allclose(successful.forecast, successful.raw_forecast)


def test_garch_forecasts_carry_an_unfiltered_variance_column(synthetic_daily):
    data = synthetic_daily
    rows = garch_forecasts(data.returns, data.rv, (1,), origins=data.index[400:402])
    successful = rows.loc[rows.status.eq("ok")]
    assert len(successful)
    assert not successful.insanity_filtered.any()
    assert np.allclose(successful.forecast, successful.forecast_filtered)
