"""Five-minute regular-session variation from start-labelled minute bars.

RV = sum(r**2), BV = pi/2 * n/(n-1) * sum(abs(r[i]*r[i-1])),
RQ = n/3 * sum(r**4). Units are daily variance and squared daily variance;
overnight returns are separate. Missing bars are never forward-filled.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from p3.data.storage import csv_days, write_frame

TIMEZONES = ("America/New_York", "America/Chicago", "America/Los_Angeles", "America/Denver")


def infer_timezone(path: Path, *, chunksize=100_000) -> tuple[str, dict]:
    counts = {zone: Counter() for zone in TIMEZONES}
    rows = 0
    previous = None
    for chunk in pd.read_csv(path, usecols=["date"], chunksize=chunksize):
        stamps = pd.DatetimeIndex(pd.to_datetime(chunk.date))
        if stamps.tz is not None or stamps.hasnans or not stamps.is_monotonic_increasing:
            raise ValueError("Expected increasing, naive minute timestamps.")
        if previous is not None and stamps[0] < previous:
            raise ValueError("Minute timestamps decrease between chunks.")
        rows += len(stamps)
        stamps = stamps.drop_duplicates()
        if previous is not None:
            stamps = stamps[stamps > previous]
        if stamps.empty:
            continue
        previous = stamps[-1]
        for zone in TIMEZONES:
            local = stamps.tz_localize(zone, ambiguous="raise", nonexistent="raise").tz_convert("America/New_York")
            minute = local.hour * 60 + local.minute
            regular = local[(minute >= 570) & (minute < 960)]
            day_counts = pd.Series(regular.tz_localize(None).normalize()).value_counts()
            counts[zone].update(day_counts.to_dict())
    scores = {zone: {"full_days": sum(n == 390 for n in days.values()),
                     "regular_rows": sum(days.values())} for zone, days in counts.items()}
    ranking = sorted(scores, key=lambda zone: (scores[zone]["full_days"], scores[zone]["regular_rows"]), reverse=True)
    first, second = ranking[:2]
    if scores[first]["full_days"] == 0 or scores[first] == scores[second]:
        raise ValueError("Minute timezone is ambiguous or has no complete regular session.")
    return first, {"input_rows": rows, "hypotheses": scores, "timezone": first}


def daily_variation(day: pd.DataFrame, timezone: str) -> dict:
    stamps = pd.DatetimeIndex(pd.to_datetime(day.date))
    if not stamps.is_monotonic_increasing:
        raise ValueError("Minute bars must be increasing within each day.")
    local = stamps.tz_localize(timezone).tz_convert("America/New_York").tz_localize(None)
    day = day.copy().set_index(local)
    input_rows = len(day)
    for column in ("open", "close"):
        day[column] = pd.to_numeric(day[column], errors="coerce")
    duplicates_removed = len(day) - day.index.nunique()
    conflicts = day.groupby(level=0)[["open", "close"]].nunique(dropna=False).gt(1).any(axis=1)
    day = day.loc[~day.index.duplicated(keep="first")].copy()
    day.loc[conflicts[conflicts].index, ["open", "close"]] = np.nan
    minute = day.index.hour * 60 + day.index.minute
    regular = day.loc[(minute >= 570) & (minute < 960)]
    date = local[0].normalize()
    start = date + pd.Timedelta(hours=9, minutes=30)
    half_end = date + pd.Timedelta(hours=12, minutes=59)
    full_end = date + pd.Timedelta(hours=15, minutes=59)
    half = len(regular) == 210 and regular.index[0] == start and regular.index[-1] == half_end
    expected = 210 if half else 390
    grid = pd.date_range(start, periods=expected, freq="min")
    prices = regular.reindex(grid)
    valid = np.isfinite(prices.close) & (prices.close > 0)
    endpoints = prices.close.to_numpy()[4::5]
    first_open = prices.open.iloc[0]
    levels = np.r_[first_open, endpoints]
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = np.diff(np.log(levels))
    good_bins = valid.to_numpy().reshape(-1, 5).all(axis=1)
    returns[~good_bins] = np.nan
    complete = (len(regular) == expected and good_bins.all() and np.isfinite(returns).all()
                and first_open > 0)
    n = len(returns)
    observed_rv = float(np.nansum(returns**2)) if np.isfinite(returns).any() else np.nan
    closing_time = half_end if half else full_end
    close = float(regular.loc[closing_time, "close"]) if closing_time in regular.index else np.nan
    if not np.isfinite(close) or close <= 0:
        close = np.nan
    return {"date": date, "bar_count": len(regular), "input_rows": input_rows,
            "duplicate_rows_removed": duplicates_removed, "conflicting_timestamps": int(conflicts.sum()),
            "five_minute_returns": int(np.isfinite(returns).sum()), "half_day_candidate": bool(half),
            "complete_session": bool(complete), "open": float(first_open), "close": close,
            "rv_observed": observed_rv, "rv": observed_rv if complete else np.nan,
            "bipower_variation": float(np.pi / 2 * n / (n - 1) * np.sum(np.abs(returns[1:] * returns[:-1])))
            if complete else np.nan,
            "realized_quarticity": float(n / 3 * np.sum(returns**4)) if complete else np.nan}


def build_minute_cache(path: Path, destination: Path, *, chunksize=100_000) -> tuple[pd.DataFrame, dict]:
    timezone, report = infer_timezone(path, chunksize=chunksize)
    rows = [daily_variation(day, timezone) for day in csv_days(
        path, usecols=["date", "open", "close"], chunksize=chunksize)]
    daily = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    if daily.date.duplicated().any():
        raise ValueError("Noncontiguous duplicate dates in minute source.")
    gap = daily.date.diff().dt.days
    previous_close = daily.close.shift()
    with np.errstate(divide="ignore", invalid="ignore"):
        daily["overnight_return"] = np.log(daily.open / previous_close).where(gap.between(1, 4))
        daily["daily_return"] = np.log(daily.close / previous_close).where(gap.between(1, 4))
    daily["overnight_squared_return"] = daily.overnight_return**2
    daily["previous_close_gap_days"] = gap
    write_frame(daily, destination)
    report.update(rows=len(daily), dates=len(daily), first_date=str(daily.date.min().date()),
                  last_date=str(daily.date.max().date()), days_below_385_bars=int((daily.bar_count < 385).sum()),
                  half_day_candidates=int(daily.half_day_candidate.sum()),
                  incomplete_sessions=int((~daily.complete_session).sum()),
                  duplicate_rows_removed=int(daily.duplicate_rows_removed.sum()),
                  conflicting_timestamps=int(daily.conflicting_timestamps.sum()))
    return daily, report
