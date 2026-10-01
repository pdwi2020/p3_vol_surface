"""Offline forecast-inference checks on synthetic losses."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from p3.research.alignment import xnys_sessions
from p3.research.inference import compare_models, diebold_mariano, holm_adjust, model_confidence_set, pointwise_losses


def synthetic_losses(n=200):
    index = xnys_sessions("2019-01-01", "2020-12-31")[:n]
    rng = np.random.default_rng(33)
    return pd.DataFrame({"A": rng.normal(1, 0.2, n), "B": rng.normal(1.03, 0.2, n)}, index=index)


def test_losses_preserve_invalid_pairs_and_daily_variance_units():
    index = synthetic_losses(6).index
    actual = pd.Series([1e-4, 2e-4, -1, np.inf, 1e-4, 0.0], index=index)
    forecasts = pd.DataFrame({"A": [2e-4, 1e-4, 1, 1, 0, 1e-4]}, index=index)
    mse = pointwise_losses(actual, forecasts, "mse")
    qlike = pointwise_losses(actual, forecasts, "qlike")
    assert mse.iloc[0, 0] == pytest.approx(1e-8)
    assert qlike.iloc[0, 0] == pytest.approx(np.log(2e-4) + 0.5 - 1)
    assert mse.iloc[2:5].isna().all().all()
    assert qlike.iloc[2:5].isna().all().all()
    assert qlike.iloc[5, 0] == pytest.approx(np.log(1e-4) - 1)
    assert len(mse) == 6


@pytest.mark.parametrize("horizon", [1, 5, 22])
@pytest.mark.parametrize("with_gaps", [False, True])
def test_dm_matches_explicit_bartlett_sums(horizon, with_gaps):
    losses = synthetic_losses()
    if with_gaps:
        losses.iloc[30:40, 0] = np.nan
        losses.iloc[75:90, 1] = np.nan
    difference = losses.A - losses.B
    n, mean = difference.count(), difference.mean()
    centered = (difference - mean).fillna(0).to_numpy()
    lrv = sum(value**2 for value in centered) / n
    for lag in range(1, horizon + 1):
        covariance = sum(centered[i] * centered[i - lag] for i in range(lag, len(centered))) / n
        lrv += 2 * (1 - lag / (horizon + 1)) * covariance
    expected = mean / np.sqrt(lrv / n)
    result = diebold_mariano(losses.A, losses.B, horizon)
    assert result["status"] == "ok" and result["n"] == n
    assert result["statistic"] == pytest.approx(expected, rel=1e-12)
    assert result["long_run_variance"] == pytest.approx(lrv, rel=1e-12)
    assert result["pvalue"] == pytest.approx(2 * norm.sf(abs(expected)), rel=1e-12)
    reversed_result = diebold_mariano(losses.B, losses.A, horizon)
    assert reversed_result["statistic"] == pytest.approx(-expected)
    if with_gaps:
        compressed = pd.Series(difference.dropna().to_numpy(), index=losses.index[:n])
        wrong = diebold_mariano(compressed, compressed * 0, horizon)
        assert abs(wrong["statistic"] - expected) > 1e-5


def test_dm_degeneracy_insufficient_samples_and_scale_invariance():
    losses = synthetic_losses()
    equal = diebold_mariano(losses.A, losses.A, 5)
    assert equal["statistic"] == 0 and equal["pvalue"] == 1
    constant = pd.Series(1.0, index=losses.index)
    assert diebold_mariano(constant, constant * 0, 5)["status"] == "degenerate_variance"
    assert diebold_mariano(losses.A.iloc[:44], losses.B.iloc[:44], 22)["status"] == "insufficient_sample"
    original = diebold_mariano(losses.A, losses.B, 5)
    tiny = diebold_mariano(losses.A * 1e-15, losses.B * 1e-15, 5)
    assert tiny["statistic"] == pytest.approx(original["statistic"], rel=1e-12)


def test_holm_known_values_with_unavailable_test():
    actual = holm_adjust(pd.Series([0.04, np.nan, 0.01, 0.03, 0.8]))
    np.testing.assert_allclose(actual, [0.09, np.nan, 0.04, 0.09, 0.8], equal_nan=True)
    assert holm_adjust(pd.Series([np.nan])).isna().all()
    with pytest.raises(ValueError):
        holm_adjust(pd.Series([1.1]))


def test_mcs_uses_longest_segment_and_earliest_tie():
    losses = synthetic_losses(200)
    losses.iloc[60:70, 0] = np.nan
    losses.iloc[130:, 0] = np.nan
    result = model_confidence_set(losses, 5, reps=100, contiguous=True)
    assert result["status"] == "ok"
    assert result["sample"] == "contiguous_segment"
    assert result["n_common"] == 120 and result["n"] == 60 and result["excluded_origins"] == 60
    assert result["first_origin"] == losses.index[0].isoformat()
    assert result["last_origin"] == losses.index[59].isoformat()
    assert result["block_size"] == 8


def test_mcs_keeps_every_common_origin_by_default():
    """One missing origin must not cost the sample on either side of it."""
    losses = synthetic_losses(200)
    losses.iloc[60:70, 0] = np.nan
    losses.iloc[130:, 0] = np.nan
    result = model_confidence_set(losses, 5, reps=100)
    assert result["status"] == "ok"
    assert result["sample"] == "common_origins"
    assert result["n_common"] == 120 and result["n"] == 120 and result["excluded_origins"] == 0
    assert result["first_origin"] == losses.index[0].isoformat()
    assert result["last_origin"] == losses.index[129].isoformat()


def test_mcs_duplicate_mapping_and_seed_reproducibility():
    losses = synthetic_losses()
    losses["A_duplicate"] = losses.A
    result = model_confidence_set(losses, 5, reps=100)
    repeated = model_confidence_set(losses, 5, reps=100)
    assert result["status"] == "ok"
    assert result == repeated
    assert result["pvalues"]["A"] == result["pvalues"]["A_duplicate"]
    assert ("A" in result["included"]) == ("A_duplicate" in result["included"])


def test_mcs_equal_constant_and_insufficient_losses():
    losses = synthetic_losses()
    losses.B = losses.A
    result = model_confidence_set(losses, 5)
    assert result["status"] == "equal_losses" and result["included"] == ["A", "B"]
    assert result["pvalues"] == {"A": 1.0, "B": 1.0}
    losses.A, losses.B = 1.0, 2.0
    assert model_confidence_set(losses, 5)["status"] == "degenerate_variance"
    assert model_confidence_set(losses.iloc[:59], 5)["status"] == "insufficient_sample"


def test_mcs_reports_bootstrap_failure(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("synthetic failure")

    monkeypatch.setattr("p3.research.inference.MCS", fail)
    result = model_confidence_set(synthetic_losses(), 5)
    assert result["status"] == "inference_failed" and not result["included"]


def test_comparison_never_ranks_different_model_samples():
    losses = synthetic_losses()
    forecasts = losses.abs() * 1e-4
    forecasts.iloc[:50, 1] = np.nan
    actual = pd.Series(1e-4, index=losses.index)
    result = compare_models(actual, forecasts, 5, "mse")
    expected = pointwise_losses(actual, forecasts, "mse").iloc[50:].mean()
    assert result["availability"] == {"A": 200, "B": 150}
    assert result["n_common"] == result["pairwise"][0]["n"] == 150
    assert result["first_origin"] == losses.index[50].isoformat()
    assert result["last_origin"] == losses.index[-1].isoformat()
    assert result["mean_loss"] == pytest.approx(expected.to_dict())
    assert result["pairwise"][0]["pvalue"] == result["pairwise"][0]["pvalue_holm"]


def test_comparison_reports_unavailable_when_no_common_origins():
    forecasts = synthetic_losses()
    forecasts.loc[:, "B"] = np.nan
    result = compare_models(pd.Series(1.0, index=forecasts.index), forecasts, 22, "qlike")
    assert result["n_common"] == 0
    assert result["first_origin"] is None and result["last_origin"] is None
    assert all(np.isnan(value) for value in result["mean_loss"].values())
    assert result["mcs"]["status"] == result["pairwise"][0]["status"] == "insufficient_sample"
