"""Common-sample losses and gap-aware forecast-comparison inference."""

from __future__ import annotations

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from arch.bootstrap import MCS
from scipy.stats import norm

from p3.research.alignment import require_sessions


def _validate_horizon(horizon: int) -> None:
    if not isinstance(horizon, (int, np.integer)) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("horizon must be a positive integer.")


def pointwise_losses(actual: pd.Series, forecasts: pd.DataFrame, loss: str) -> pd.DataFrame:
    """Keep invalid pairs missing and preserve the complete session grid."""
    require_sessions(actual.index)
    if not actual.index.equals(forecasts.index) or not forecasts.columns.is_unique:
        raise ValueError("Forecasts need unique model names and the identical session index.")
    if loss not in {"mse", "qlike"}:
        raise ValueError("loss must be mse or qlike.")
    y = actual.to_numpy(dtype=float)[:, None]
    predicted = forecasts.to_numpy(dtype=float)
    valid = np.isfinite(y) & (y >= 0) & np.isfinite(predicted) & (predicted > 0)
    safe_y, safe_prediction = np.where(valid, y, np.nan), np.where(valid, predicted, np.nan)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        values = (
            (safe_y - safe_prediction) ** 2
            if loss == "mse"
            else (np.log(safe_prediction) + safe_y / safe_prediction - 1.0)
        )
    values[~np.isfinite(values)] = np.nan
    return pd.DataFrame(values, index=actual.index, columns=forecasts.columns)


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, horizon: int) -> dict:
    """Two-sided DM with Bartlett HAC lag h, retaining missing session positions.

    Each autocovariance uses the observed-pair product sum divided by the
    total number of finite differences. Missing residuals contribute zero
    to those sums, not additional observations to the denominator.
    """
    _validate_horizon(horizon)
    require_sessions(loss_a.index)
    if not loss_a.index.equals(loss_b.index):
        raise ValueError("Losses must have identical session indices.")
    with np.errstate(invalid="ignore", over="ignore"):
        difference = loss_a.to_numpy(dtype=float) - loss_b.to_numpy(dtype=float)
    valid = np.isfinite(difference)
    n = int(valid.sum())
    result = {
        "status": "insufficient_sample",
        "n": n,
        "lag": horizon,
        "mean_difference": np.nan,
        "long_run_variance": np.nan,
        "statistic": np.nan,
        "pvalue": np.nan,
    }
    if n:
        result["mean_difference"] = float(difference[valid].mean())
    if n < max(30, 2 * horizon + 1):
        return result
    if np.all(difference[valid] == 0):
        result.update(status="equal_losses", long_run_variance=0.0, statistic=0.0, pvalue=1.0)
        return result
    magnitude = np.max(np.abs(difference[valid]))
    scaled = difference[valid] / magnitude
    centered = np.zeros(len(difference))
    centered[valid] = scaled - scaled.mean()
    lrv = float(centered @ centered / n)
    for lag in range(1, min(horizon, len(centered) - 1) + 1):
        weight = 1.0 - lag / (horizon + 1.0)
        lrv += 2.0 * weight * float(centered[lag:] @ centered[:-lag]) / n
    if not np.isfinite(lrv) or lrv <= 0 or np.ptp(scaled) == 0:
        result["status"] = "degenerate_variance"
        return result
    statistic = float(scaled.mean() / np.sqrt(lrv / n))
    result.update(
        status="ok",
        long_run_variance=float(lrv * magnitude**2),
        statistic=statistic,
        pvalue=float(2.0 * norm.sf(abs(statistic))),
    )
    return result


def holm_adjust(pvalues: pd.Series) -> pd.Series:
    """Holm adjustment over available tests; unavailable entries stay missing."""
    values = pvalues.to_numpy(dtype=float)
    finite = np.isfinite(values)
    if ((values[finite] < 0) | (values[finite] > 1)).any():
        raise ValueError("p-values must lie between zero and one.")
    ordered = np.flatnonzero(finite)
    ordered = ordered[np.argsort(values[ordered], kind="stable")]
    adjusted = np.full(len(values), np.nan)
    adjusted[ordered] = np.minimum(1.0, np.maximum.accumulate(values[ordered] * np.arange(len(ordered), 0, -1)))
    return pd.Series(adjusted, index=pvalues.index, name="pvalue_holm")


def _longest_segment(mask: np.ndarray) -> slice:
    transitions = np.diff(np.r_[False, mask, False].astype(int))
    starts, ends = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
    if not len(starts):
        return slice(0, 0)
    best = int(np.argmax(ends - starts))
    return slice(int(starts[best]), int(ends[best]))


def model_confidence_set(losses: pd.DataFrame, horizon: int, *, reps: int = 1000, seed: int = 1729,
                         contiguous: bool = False) -> dict:
    """10% range-statistic MCS on the common origins.

    ``contiguous`` restricts the sample to the longest unbroken run of common
    origins, which is what a stationary bootstrap strictly assumes. That
    restriction is expensive: a single missing origin splits the sample, and on
    the registered panel it discarded 2010 to 2013 entirely. The default drops
    only the non-common rows and keeps the rest in order, mispairing adjacent
    observations across the few remaining gaps rather than deleting a regime.
    Both are reported.
    """
    _validate_horizon(horizon)
    require_sessions(losses.index)
    if (
        len(losses.columns) < 2
        or not losses.columns.is_unique
        or not all(isinstance(name, str) for name in losses.columns)
    ):
        raise ValueError("MCS requires at least two unique string model names.")
    if reps < 1:
        raise ValueError("reps must be positive.")
    common = np.isfinite(losses.to_numpy(dtype=float)).all(axis=1)
    segment = losses.iloc[_longest_segment(common)] if contiguous else losses.loc[common]
    n = len(segment)
    result = {
        "status": "insufficient_sample",
        "sample": "contiguous_segment" if contiguous else "common_origins",
        "n_common": int(common.sum()),
        "n": n,
        "excluded_origins": int(common.sum()) - n,
        "first_origin": None,
        "last_origin": None,
        "block_size": max(horizon, int(np.ceil(np.sqrt(n)))),
        "reps": reps,
        "seed": seed,
        "size": 0.1,
        "method": "R",
        "bootstrap": "stationary",
        "included": [],
        "pvalues": {name: np.nan for name in losses.columns},
    }
    if n:
        result.update(first_origin=segment.index[0].isoformat(), last_origin=segment.index[-1].isoformat())
    if n < max(60, 2 * horizon + 1):
        return result
    representatives, mapping = [], {}
    for name in segment.columns:
        match = next((other for other in representatives if np.array_equal(segment[name], segment[other])), None)
        if match is None:
            representatives.append(name)
        mapping[name] = name if match is None else match
    if len(representatives) == 1:
        result.update(
            status="equal_losses", included=list(segment.columns), pvalues={name: 1.0 for name in segment.columns}
        )
        return result
    unique = segment[representatives]
    for left, right in combinations(representatives, 2):
        if np.ptp(unique[left].to_numpy() - unique[right].to_numpy()) == 0:
            result["status"] = "degenerate_variance"
            return result
    magnitude = float(np.max(np.abs(unique.to_numpy())))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            fitted = MCS(
                unique / magnitude,
                size=0.1,
                reps=reps,
                block_size=result["block_size"],
                method="R",
                bootstrap="stationary",
                seed=seed,
            )
            fitted.compute()
            pvalues = fitted.pvalues["Pvalue"]
        if not np.isfinite(pvalues.to_numpy()).all():
            result["status"] = "nonfinite_inference"
            return result
        result.update(
            status="ok",
            included=[name for name in segment.columns if mapping[name] in fitted.included],
            pvalues={name: float(pvalues.loc[mapping[name]]) for name in segment.columns},
        )
    except (ValueError, RuntimeError, ArithmeticError, RuntimeWarning, np.linalg.LinAlgError):
        result["status"] = "inference_failed"
    return result


def compare_models(actual: pd.Series, forecasts: pd.DataFrame, horizon: int, loss: str) -> dict:
    """Score and test a preselected group on identical origins and targets."""
    _validate_horizon(horizon)
    losses = pointwise_losses(actual, forecasts, loss)
    common = losses.notna().all(axis=1)
    common_dates = losses.index[common]
    common_losses = losses.where(common, axis=0)
    pairs = []
    for left, right in combinations(losses.columns, 2):
        pairs.append(
            {"model_a": left, "model_b": right, **diebold_mariano(common_losses[left], common_losses[right], horizon)}
        )
    pair_table = pd.DataFrame(pairs)
    if len(pair_table):
        pair_table["pvalue_holm"] = holm_adjust(pair_table["pvalue"])
    return {
        "horizon": horizon,
        "loss": loss,
        "n_common": int(common.sum()),
        "first_origin": common_dates[0].isoformat() if len(common_dates) else None,
        "last_origin": common_dates[-1].isoformat() if len(common_dates) else None,
        "availability": losses.notna().sum().to_dict(),
        "mean_loss": common_losses.mean().to_dict(),
        "pairwise": pair_table.to_dict(orient="records"),
        "mcs": model_confidence_set(common_losses, horizon),
        "mcs_contiguous": model_confidence_set(common_losses, horizon, contiguous=True),
    }
