"""Registered daily forecasting panel and common-sample result tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from p3.research.alignment import align_daily, finite_values, future_mean, require_sessions, session_returns
from p3.research.forecasts import MODELS, regression_forecasts
from p3.research.inference import compare_models

HORIZONS = (1, 5, 22)
# "floored" is the preregistered primary specification; "filtered" applies the
# Bollerslev, Patton and Quaedvlieg (2016) insanity filter as a secondary one.
FORECAST_VARIANTS = {"floored": "forecast", "filtered": "forecast_filtered"}
GROUPS = {
    "primary_four_model": ("HAR-RV", "HARQ", "HAR+VIX", "GARCH"),
    "longer_three_model": ("HAR-RV", "HARQ", "GARCH"),
    "secondary_spy": ("HAR-RV", "HAR+VIX", "HAR+SPY-IV30"),
}
DATE_COLUMNS = ("date", "training_start", "last_training_origin", "last_label_session")


def prepare_forecast_data(minute, vix, implied, *, start="2008-01-22", end="2021-05-06"):
    """Preserve the exchange-session grid, completeness and half-day flags."""
    aligned, excluded = {}, []
    for name, frame in (("minute", minute), ("vix", vix), ("implied", implied)):
        result = align_daily(frame.set_index("date"), start, end)
        aligned[name] = result.data
        if not result.excluded.empty:
            excluded.append(result.excluded.reset_index().assign(source=name)[["date", "source", "exclusion_reason"]])
    raw = aligned["minute"]
    complete = raw.complete_session.eq(True)
    data = pd.DataFrame({
        "rv": finite_values(raw.rv, nonnegative=True).where(complete),
        "rq": finite_values(raw.realized_quarticity, nonnegative=True).where(complete),
        "close": finite_values(raw.close).where(raw.close > 0),
        "vix": finite_values(aligned["vix"].vix).where(aligned["vix"].vix > 0),
        "spy_iv30": finite_values(aligned["implied"].observed_variance, nonnegative=True),
        "complete_session": raw.complete_session,
        "half_day_candidate": raw.half_day_candidate,
        "minute_source_present": raw.index.isin(minute.date),
    })
    data["returns"] = session_returns(data.close)
    excluded_frame = pd.concat(excluded, ignore_index=True) if excluded else pd.DataFrame(
        columns=["date", "source", "exclusion_reason"])
    return data, excluded_frame


def fit_regressions(data, origins):
    """Batch the inexpensive regressions, keeping all training history causal."""
    require_sessions(data.index)
    frames = []
    for horizon in HORIZONS:
        for model in MODELS:
            frames.append(regression_forecasts(
                data.rv, horizon, model, rq=data.rq, vix=data.vix, spy_iv30=data.spy_iv30,
                start="2019-01-01" if model == "HAR+SPY-IV30" else "2010-01-01",
                min_training=252, origins=origins,
            ))
    return pd.concat(frames, ignore_index=True)


def encode_forecasts(frame):
    """Encode timestamps explicitly; keep full floating-point JSON precision."""
    frame = frame.copy()
    for name in DATE_COLUMNS:
        if name in frame:
            frame[name] = frame[name].map(lambda value: pd.Timestamp(value).isoformat() if pd.notna(value) else None)
    return frame.to_dict(orient="records")


def decode_forecasts(records):
    frame = pd.DataFrame(records)
    for name in DATE_COLUMNS:
        if name in frame:
            frame[name] = pd.to_datetime(frame[name]).astype("datetime64[ns]")
    for name in ("actual", "forecast", "forecast_filtered", "raw_forecast", "training_n", "fit_rank"):
        if name in frame:
            frame[name] = pd.to_numeric(frame[name], errors="coerce")
    return frame.reindex(columns=sorted(frame.columns))


def validate_forecasts(data, forecasts, origins):
    """Reject duplicate, shifted-target or unsuccessful-fit forecast records."""
    if forecasts.duplicated(["date", "model", "horizon"]).any():
        raise ValueError("Duplicate forecast records.")
    if not forecasts.date.isin(origins).all() or not forecasts.horizon.isin(HORIZONS).all():
        raise ValueError("Forecast dates or horizons do not match the selected origins.")
    expected = {(date, model, horizon) for date in origins for model in (*MODELS, "GARCH")
                if model != "HAR+SPY-IV30" or date >= pd.Timestamp("2019-01-01") for horizon in HORIZONS}
    actual_keys = set(forecasts[["date", "model", "horizon"]].itertuples(index=False, name=None))
    if actual_keys != expected:
        raise ValueError("Missing or unexpected model-origin forecasts.")
    success = forecasts.status.eq("ok")
    for column in FORECAST_VARIANTS.values():
        valid_forecast = np.isfinite(forecasts[column]) & (forecasts[column] > 0)
        if not success.equals(valid_forecast):
            raise ValueError("Failed fits must not supply successful forecasts.")
    filtered = forecasts.loc[forecasts.insanity_filtered.eq(True)]
    if (filtered.forecast == filtered.forecast_filtered).any():
        raise ValueError("A filtered forecast must differ from its floored counterpart.")
    if (forecasts.loc[success, "training_n"] < 252).any():
        raise ValueError("Forecast has insufficient training history.")
    for horizon in HORIZONS:
        target = future_mean(data.rv, horizon)
        selected = forecasts.loc[forecasts.horizon.eq(horizon)]
        if not np.allclose(selected.actual, target.reindex(pd.DatetimeIndex(selected.date)),
                           rtol=1e-12, atol=1e-15, equal_nan=True):
            raise ValueError("Forecast target differs from the registered future window.")
    regressions = forecasts.loc[forecasts.model.ne("GARCH") & forecasts.last_label_session.notna()]
    if (regressions.last_label_session > regressions.date).any():
        raise ValueError("Training label extends beyond its forecast origin.")


def forecast_comparison(data, forecasts, origins, group, horizon, loss, variant="floored"):
    """All models in each group are scored on identical origins and targets."""
    if group not in GROUPS:
        raise ValueError("Unknown registered comparison group.")
    if variant not in FORECAST_VARIANTS:
        raise ValueError("Unknown forecast variant.")
    dates = origins[origins >= pd.Timestamp("2019-01-01")] if group == "secondary_spy" else origins
    actual = future_mean(data.rv, horizon).reindex(dates)
    selected = forecasts.loc[forecasts.horizon.eq(horizon)]
    matrix = selected.pivot(index="date", columns="model", values=FORECAST_VARIANTS[variant]).reindex(
        index=dates, columns=GROUPS[group])
    return {**compare_models(actual, matrix, horizon, loss), "forecast_variant": variant}


def forecast_summary(forecasts, comparisons):
    """Flatten availability, matched losses, DM tests and MCS diagnostics."""
    rows = []
    for (model, horizon), part in forecasts.groupby(["model", "horizon"], sort=True):
        successful = part.loc[part.status.eq("ok")]
        scored = successful.loc[np.isfinite(successful.actual) & (successful.actual >= 0)]
        rows.append({"kind": "model_availability", "model": model, "horizon": horizon,
                     "origin_count": len(part), "forecast_count": len(successful), "scored_count": len(scored),
                     "floored_count": int(successful.floored.sum()),
                     "insanity_filtered_count": int(successful.insanity_filtered.sum()),
                     "training_n_max": int(part.training_n.max()),
                     "first_forecast_origin": str(successful.date.min().date()) if len(successful) else None,
                     "last_forecast_origin": str(successful.date.max().date()) if len(successful) else None,
                     "first_scored_origin": str(scored.date.min().date()) if len(scored) else None,
                     "last_scored_origin": str(scored.date.max().date()) if len(scored) else None})
        for status, count in part.status.value_counts().items():
            rows.append({"kind": "fit_status", "model": model, "horizon": horizon,
                         "status": status, "count": int(count)})
    for group, report in comparisons:
        common = {"group": group, "horizon": report["horizon"], "loss": report["loss"],
                  "forecast_variant": report["forecast_variant"],
                  "n_common": report["n_common"], "first_origin": report["first_origin"],
                  "last_origin": report["last_origin"]}
        for model in GROUPS[group]:
            rows.append({**common, "kind": "common_loss", "model": model, "mean_loss": report["mean_loss"][model],
                         "individual_available": report["availability"][model],
                         "status": "ok" if report["n_common"] else "no_common_origins"})
        for pair in report["pairwise"]:
            rows.append({**common, "kind": "pairwise_dm", **pair})
        for kind in ("mcs", "mcs_contiguous"):
            mcs = report[kind]
            inference_available = mcs["status"] in ("ok", "equal_losses")
            for model in GROUPS[group]:
                rows.append({**common, "kind": kind, "model": model, "status": mcs["status"],
                             "mcs_sample": mcs["sample"],
                             "n": mcs["n"], "excluded_origins": mcs["excluded_origins"],
                             "segment_first_origin": mcs["first_origin"],
                             "segment_last_origin": mcs["last_origin"],
                             "block_size": mcs["block_size"], "bootstrap_reps": mcs["reps"],
                             "bootstrap_seed": mcs["seed"], "mcs_size": mcs["size"],
                             "mcs_method": mcs["method"], "bootstrap": mcs["bootstrap"],
                             "pvalue": mcs["pvalues"][model],
                             "included": model in mcs["included"] if inference_available else None})
    result = pd.DataFrame(rows)
    return result.reindex(columns=sorted(result.columns))
