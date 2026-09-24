"""Explicit exchange-session alignment without filling missing observations."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version

import exchange_calendars as xcals
import numpy as np
import pandas as pd


def _validate_dates(index: pd.Index) -> None:
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("Expected a DatetimeIndex of session dates.")
    if index.tz is not None or index.hasnans or not index.equals(index.normalize()):
        raise ValueError("Session dates must be timezone-naive midnight dates without NaT.")
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("Session dates must be unique and increasing.")


def xnys_sessions(start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DatetimeIndex:
    """Return all XNYS session labels in an inclusive date interval."""
    bounds = pd.DatetimeIndex([pd.Timestamp(start), pd.Timestamp(end)])
    if bounds.tz is not None or bounds.hasnans or not bounds.equals(bounds.normalize()):
        raise ValueError("Calendar bounds must be timezone-naive midnight dates.")
    if bounds[0] > bounds[1]:
        raise ValueError("Calendar start must not follow end.")
    # Padding supports intervals containing only non-session dates.
    calendar = xcals.get_calendar("XNYS", start=bounds[0] - pd.Timedelta(days=7), end=bounds[1] + pd.Timedelta(days=7))
    return calendar.sessions_in_range(*bounds).rename("date")


def require_sessions(index: pd.Index) -> None:
    """Reject compressed gaps and non-session dates in an analysis index."""
    _validate_dates(index)
    if len(index) and not index.equals(xnys_sessions(index[0], index[-1])):
        raise ValueError("Index must include every XNYS session; reindex missing rows first.")


@dataclass(frozen=True)
class SessionAlignment:
    data: pd.DataFrame
    excluded: pd.DataFrame
    calendar_version: str


def align_daily(data: pd.DataFrame, start: str, end: str) -> SessionAlignment:
    """Retain missing sessions and return excluded source dates with reasons."""
    _validate_dates(data.index)
    sessions = xnys_sessions(start, end)
    excluded = data.loc[~data.index.isin(sessions)].copy()
    in_window = (excluded.index >= pd.Timestamp(start)) & (excluded.index <= pd.Timestamp(end))
    excluded["exclusion_reason"] = np.where(in_window, "non_session", "outside_window")
    return SessionAlignment(data.reindex(sessions), excluded, version("exchange-calendars"))


def finite_values(series: pd.Series, *, nonnegative: bool = False) -> pd.Series:
    """Coerce invalid values to missing while preserving every row."""
    values = pd.to_numeric(series, errors="coerce").astype(float)
    valid = np.isfinite(values)
    if nonnegative:
        valid &= values >= 0
    return values.where(valid)


def future_mean(series: pd.Series, horizon: int) -> pd.Series:
    """At t, return the complete mean over t+1 through t+h sessions."""
    require_sessions(series.index)
    if not isinstance(horizon, (int, np.integer)) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("horizon must be a positive integer.")
    values = finite_values(series, nonnegative=True)
    return values.rolling(horizon, min_periods=horizon).mean().shift(-horizon).rename("actual")


def session_returns(close: pd.Series) -> pd.Series:
    """Log returns only between consecutive sessions with positive closes."""
    require_sessions(close.index)
    valid = finite_values(close)
    valid = valid.where(valid > 0)
    return np.log(valid).diff().rename("returns")
