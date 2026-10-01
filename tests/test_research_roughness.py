"""Offline synthetic scaling, vector bootstrap and pricing information sets."""

import json

import numpy as np
import pandas as pd
import pytest

from p3.research.alignment import xnys_sessions
from p3.research.rough_pricing import price_smile, pricing_study, select_smile
from p3.research.roughness import Q_VALUES, increment_moments, roughness_study
from p3.research.run_roughness import run_roughness_study


@pytest.fixture
def synthetic_rv():
    dates = xnys_sessions("2015-01-02", "2021-05-06")
    rng = np.random.default_rng(23)
    return pd.Series(np.exp(-9 + np.cumsum(rng.normal(0, .02, len(dates)))), index=dates)


def test_synthetic_increment_vectors_preserve_missing_endpoints(synthetic_rv):
    rv = synthetic_rv.copy()
    rv.iloc[10] = np.nan
    rv.iloc[80] = 0
    vectors = increment_moments(rv)
    expected = abs(.5 * np.log(rv.iloc[6]) - .5 * np.log(rv.iloc[1]))**2
    assert vectors[1, 4, 3] == pytest.approx(expected)
    assert np.isnan(vectors[10]).all() and np.isnan(vectors[80]).all()
    assert np.isnan(vectors[9, 0]).all()
    assert np.isnan(vectors[-5:, 4]).all()
    assert np.isfinite(vectors[1, 20]).all()  # Interior missing levels do not compress endpoint distance.


@pytest.mark.parametrize("h", [.2, .35])
def test_synthetic_fractional_brownian_scaling_recovers_known_h(h):
    n = 8192
    lag = np.arange(n + 1)
    covariance = .5 * (abs(lag - 1)**(2 * h) - 2 * lag**(2 * h) + (lag + 1)**(2 * h))
    embedding = np.r_[covariance[:n], covariance[n:0:-1]]
    eigenvalues = np.fft.fft(embedding).real
    assert eigenvalues.min() > -1e-10
    rng = np.random.default_rng(55)
    increments = np.fft.ifft(np.sqrt(np.maximum(eigenvalues, 0)) * np.fft.fft(rng.normal(size=2 * n))).real[:n]
    dates = xnys_sessions("1980-01-02", "2020-01-01")[:n]
    rv = pd.Series(np.exp(2 * (-4 + .02 * np.cumsum(increments))), index=dates)
    summary, _ = roughness_study(rv, reps=5)
    estimates = summary.loc[summary.kind.eq("roughness_estimate")]
    # Fixed before historical estimation; finite-sample scaling is approximate.
    assert (abs(estimates.h - h) < .06).all()
    assert estimates.r_squared.gt(.98).all()


def test_synthetic_bootstrap_is_deterministic_and_matches_joint_circular_resample(synthetic_rv):
    summary, bootstrap = roughness_study(synthetic_rv, reps=12, block_length=100, seed=1729)
    repeated, repeated_bootstrap = roughness_study(synthetic_rv, reps=12, block_length=100, seed=1729)
    pd.testing.assert_frame_equal(summary, repeated)
    pd.testing.assert_frame_equal(bootstrap, repeated_bootstrap)
    vectors = increment_moments(synthetic_rv)
    rng = np.random.default_rng(1729)
    starts = rng.integers(0, len(vectors), size=int(np.ceil(len(vectors) / 100)))
    indices = ((starts[:, None] + np.arange(100)) % len(vectors)).ravel()[:len(vectors)]
    moments = np.nanmean(vectors[indices], axis=0)
    design = np.column_stack([np.ones(50), np.log(np.arange(1, 51))])
    expected = np.linalg.lstsq(design, np.log(moments), rcond=None)[0][1] / np.asarray(Q_VALUES)
    np.testing.assert_allclose(bootstrap.iloc[0], expected, rtol=1e-12)
    estimates = summary.loc[summary.kind.eq("roughness_estimate")]
    np.testing.assert_allclose(estimates.ci_lower, np.quantile(bootstrap, .025, axis=0))
    assert estimates.bootstrap_valid.eq(12).all()


def test_synthetic_constant_or_sparse_moments_remain_unavailable(synthetic_rv):
    summary, bootstrap = roughness_study(synthetic_rv * 0 + .0001, reps=3)
    assert summary.loc[summary.kind.eq("roughness_estimate"), "status"].eq("unavailable_moments").all()
    assert bootstrap.isna().all().all()
    summary, _ = roughness_study(synthetic_rv.iloc[:120], reps=3)
    estimates = summary.loc[summary.kind.eq("roughness_estimate")]
    assert estimates.h.isna().all() and estimates.pairs_min.eq(70).all()


@pytest.fixture
def synthetic_pricing_smile():
    strikes = np.linspace(.85, 1.15, 19)
    frame = pd.DataFrame({"date": pd.Timestamp("2019-01-02"), "expiration": pd.Timestamp("2019-02-01"),
                          "dte": 30, "ttm": 30 / 365, "forward": 1., "strike": strikes,
                          "log_moneyness": np.log(strikes), "implied_vol": .2,
                          "option_type": np.where(strikes < 1, "put", "call")})
    slices = [{"status": "ok", "butterfly_pass": True, "dte": 30, "expiration": "2019-02-01"}]
    return frame, slices


def test_synthetic_smile_selection_uses_passing_expiry_and_ranked_strikes(synthetic_pricing_smile):
    panel, slices = synthetic_pricing_smile
    smile, metadata = select_smile(panel, slices)
    assert len(smile) == 11 and metadata["xi0"] == pytest.approx(.04)
    expected = panel.iloc[np.rint(np.linspace(0, len(panel) - 1, 11)).astype(int)].strike.to_numpy()
    np.testing.assert_array_equal(smile.strike, expected)
    assert select_smile(panel, [{**slices[0], "butterfly_pass": False}]) == (None, None)
    assert select_smile(panel.loc[panel.strike.gt(1)], slices) == (None, None)
    farther = panel.assign(expiration=pd.Timestamp("2019-02-02"), dte=31)
    smile, metadata = select_smile(pd.concat([farther, panel]), [
        {**slices[0], "expiration": "2019-02-02", "dte": 31}, slices[0]])
    assert metadata["dte"] == 30


def test_synthetic_pricing_standard_errors_use_antithetic_pairs(synthetic_pricing_smile, monkeypatch):
    panel, slices = synthetic_pricing_smile
    smile, metadata = select_smile(panel, slices)
    terminal = np.array([.8, .9, 1.3, 1.4])
    monkeypatch.setattr("p3.research.rough_pricing.simulate_rbergomi",
                        lambda **kwargs: (np.column_stack([np.ones(4), terminal]), None))
    frame, report = price_smile(smile, h=.2, eta=1., rho=-.7, xi0=metadata["xi0"], n_paths=4, seed=1)
    call = frame.loc[frame.normalized_strike.eq(1.)].iloc[0]
    pairs = np.array([.15, .2])
    assert call.price == pytest.approx(pairs.mean())
    assert call.price_standard_error == pytest.approx(pairs.std(ddof=1) / np.sqrt(2))
    assert report["terminal_mean"] == pytest.approx(terminal.mean())
    assert np.isfinite(frame.model_iv).all()


def test_synthetic_pricing_grid_fixes_empirical_h_and_uses_independent_final_seed(synthetic_pricing_smile, monkeypatch):
    smile, metadata = select_smile(*synthetic_pricing_smile)
    calls = []

    def synthetic_price(frame, **kwargs):
        calls.append(kwargs)
        report = {"status": "ok", **kwargs, "iv_rmse_vol_points": abs(kwargs["eta"] - 1.) + abs(kwargs["rho"] + .5)}
        return pd.DataFrame({"kind": ["pricing_strike"], "model_iv": [.2]}), report

    monkeypatch.setattr("p3.research.rough_pricing.price_smile", synthetic_price)
    result = pricing_study(smile, metadata, .17)
    assert len(calls) == 17 and {row["h"] for row in calls} == {.17}
    assert {row["n_paths"] for row in calls[:-1]} == {4096}
    assert {row["seed"] for row in calls[:-1]} == {1701}
    assert calls[-1]["seed"] == 1702 and calls[-1]["n_paths"] == 16384
    assert calls[-1]["eta"] == 1. and calls[-1]["rho"] == -.5
    assert result.loc[result.kind.eq("pricing_final"), "status"].iloc[0] == "ok"
    for h in (0., .5, np.nan):
        unavailable = pricing_study(smile, metadata, h)
        assert unavailable.status.iloc[0] == "h_outside_domain"
    assert len(calls) == 17


def test_synthetic_pricing_reports_failed_grid_without_fallback(synthetic_pricing_smile, monkeypatch):
    smile, metadata = select_smile(*synthetic_pricing_smile)

    def fail(*args, **kwargs):
        raise ValueError("synthetic simulation failure")

    monkeypatch.setattr("p3.research.rough_pricing.price_smile", fail)
    result = pricing_study(smile, metadata, .17)
    assert result.loc[result.kind.eq("pricing_grid"), "status"].eq("simulation_failed").all()
    assert result.iloc[-1].status == "no_successful_grid"


def test_synthetic_runner_resumes_and_refuses_benchmark_publication(synthetic_rv, synthetic_pricing_smile,
                                                                  base_config, monkeypatch):
    minute = pd.DataFrame({"date": synthetic_rv.index, "rv": synthetic_rv.to_numpy(),
                           "complete_session": True, "half_day_candidate": False})
    monkeypatch.setattr("p3.research.run_roughness.verified_minute", lambda config: (minute, "synthetic-minute"))
    smile, metadata = select_smile(*synthetic_pricing_smile)
    monkeypatch.setattr("p3.research.run_roughness._select_historical_smile",
                        lambda config: (smile, metadata, {"source": "synthetic-smile"}))
    calls = []

    def synthetic_price(frame, **kwargs):
        calls.append(kwargs)
        return pd.DataFrame({"kind": ["pricing_strike"], "model_iv": [.2]}), {
            "status": "ok", "eta": kwargs["eta"], "rho": kwargs["rho"], "iv_rmse_vol_points": 1.}

    monkeypatch.setattr("p3.research.rough_pricing.price_smile", synthetic_price)
    with pytest.raises(ValueError, match="1000"):
        run_roughness_study(base_config, bootstrap_reps=5, publish=True)
    first = run_roughness_study(base_config, bootstrap_reps=5)
    assert first["status"] == "partial" and not first["cached_roughness"]
    output = base_config.paths.cache_dir / "research" / "roughness" / "runs" / first["run_id"]
    original = (output / "roughness.csv").read_bytes()
    resumed = run_roughness_study(base_config, bootstrap_reps=5)
    assert resumed["cached_roughness"] and len(calls) == 17
    assert (output / "roughness.csv").read_bytes() == original
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["key"]["settings"]["steps"] == 128
