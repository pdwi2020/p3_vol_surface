"""Causal daily quote filtering and source-to-source coverage diagnostics."""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from p3.data.storage import DailyParquet, write_days, write_frame
from p3.data_loader import REQUIRED_OPTION_COLUMNS, prepare_option_quotes
from p3.forward import SUCCESS_STATUSES, estimate_forwards
from p3.implied_vol import filter_otm_quotes

KEYS = ["date", "expiration", "strike", "option_type"]


def clean_day(raw, previous, config, *, source, curve=None):
    current = prepare_option_quotes(raw, config, source=source)
    frames = [current] if previous is None else [previous, current]
    forwards = estimate_forwards(pd.concat(frames, ignore_index=True), curve=curve,
                                 max_relative_spread=config.quote_filters.max_relative_spread)
    for name in ("date", "expiration"):
        forwards[name] = pd.to_datetime(forwards[name])
    forwards = forwards.loc[forwards.date.eq(raw.date.iloc[0])].copy()
    if current.empty:
        return pd.DataFrame(columns=REQUIRED_OPTION_COLUMNS), current, forwards
    panel = current.merge(forwards, on=["underlier", "date", "expiration"], validate="many_to_one")
    cleaned = filter_otm_quotes(panel, **config.quote_filters.model_dump())
    return cleaned[REQUIRED_OPTION_COLUMNS].reset_index(drop=True), current, forwards


def build_quality_cache(reader: DailyParquet, year: int, destination: Path, config, *, source: str,
                        curve=None) -> dict:
    dates = [date for date in reader.dates if date.year == year]
    counts, status, spot_sources = Counter(), Counter(), Counter()
    diagnostics = []
    previous = None
    first_index = reader.dates.index(dates[0])
    if first_index:
        previous = prepare_option_quotes(reader.read(reader.dates[first_index - 1]), config, source=source)

    def days():
        nonlocal previous
        for date in dates:
            raw = reader.read(date)
            cleaned, current, forwards = clean_day(raw, previous, config, source=source, curve=curve)
            previous = current
            in_scope = (forwards.expiration - forwards.date).dt.days.between(
                config.quote_filters.min_dte, config.quote_filters.max_dte)
            relevant = forwards.loc[in_scope]
            status.update(relevant.forward_status)
            diagnostics.append(forwards)
            usable = int((cleaned.groupby("expiration").strike.nunique() >= config.calibration.min_quotes_per_smile).sum())
            counts.update(input_rows=len(raw), canonical_rows=len(current), kept_rows=len(cleaned), dates=1,
                          days_below_five_usable_expiries=int(usable < 5), usable_expiries=usable,
                          missing_spot_rows=int(raw.spot.isna().sum()),
                          duplicate_quote_rows=int(raw.duplicated(KEYS).sum()))
            spot_sources.update(raw.spot_source.drop_duplicates())
            yield cleaned

    strings = {"underlier", "option_type", "forward_status", "source"}
    schema = pa.schema([(name, pa.timestamp("us") if name in ("date", "expiration") else
                         pa.string() if name in strings else pa.float64()) for name in REQUIRED_OPTION_COLUMNS])
    write_days(days(), destination, schema=schema)
    write_frame(pd.concat(diagnostics, ignore_index=True), destination.with_name(destination.stem + "_forwards.parquet"))
    return {**dict(counts), "forward_status_counts": dict(status),
            "forward_fit_failures": sum(n for name, n in status.items() if name not in SUCCESS_STATUSES),
            "spot_reference_days": dict(spot_sources), "year": year,
            "first_date": str(dates[0].date()), "last_date": str(dates[-1].date())}


def compare_day(raw_left, raw_right, clean_left, clean_right) -> tuple[dict, np.ndarray, np.ndarray]:
    def eligible(frame):
        mask = (frame[KEYS].notna().all(axis=1) & frame.option_type.isin(["call", "put"])
                & (frame.strike > 0) & np.isfinite(frame.mid) & (frame.mid > 0)
                & (frame.bid >= 0) & (frame.ask >= frame.bid))
        return frame.loc[mask, KEYS + ["mid"]].drop_duplicates(KEYS, keep="last")

    left, right = eligible(raw_left), eligible(raw_right)
    matched = left.merge(right, on=KEYS, suffixes=("_left", "_right"), validate="one_to_one")
    if clean_left.empty or clean_right.empty:
        ivs = pd.DataFrame(columns=["implied_vol_left", "implied_vol_right"], dtype=float)
    else:
        ivs = clean_left[KEYS + ["implied_vol"]].merge(clean_right[KEYS + ["implied_vol"]], on=KEYS,
                                                       suffixes=("_left", "_right"), validate="one_to_one")
    mid_diff = np.abs(matched.mid_left - matched.mid_right).to_numpy()
    iv_diff = np.abs(ivs.implied_vol_left - ivs.implied_vol_right).to_numpy()
    row = {"left_quotes": len(left), "right_quotes": len(right), "matched_quotes": len(matched),
           "left_filtered_quotes": len(clean_left), "right_filtered_quotes": len(clean_right),
           "matched_filtered_iv_quotes": len(ivs)}
    return row, mid_diff, iv_diff


def crosscheck(left: DailyParquet, right: DailyParquet, clean_left: DailyParquet, clean_right: DailyParquet):
    """Exact annual medians; hold only numeric differences for one year."""
    rows = []
    overlap = sorted(set(left.dates) & set(right.dates))
    for year in sorted({date.year for date in overlap}):
        counts, mid_diffs, iv_diffs = Counter(), [], []
        dates = [date for date in overlap if date.year == year]
        for date in dates:
            lclean = clean_left.read(date) if date in clean_left.groups else pd.DataFrame(columns=REQUIRED_OPTION_COLUMNS)
            rclean = clean_right.read(date) if date in clean_right.groups else pd.DataFrame(columns=REQUIRED_OPTION_COLUMNS)
            row, mids, ivs = compare_day(left.read(date), right.read(date), lclean, rclean)
            counts.update(row)
            mid_diffs.append(mids)
            iv_diffs.append(ivs)
        mids, ivs = np.concatenate(mid_diffs), np.concatenate(iv_diffs)
        rows.append({"year": year, "left_source": "kaggle_iv", "right_source": "optionsdx",
                     "overlap_dates": len(dates),
                     "left_dates": sum(date.year == year for date in left.dates),
                     "right_dates": sum(date.year == year for date in right.dates), **dict(counts),
                     "left_coverage": counts["matched_quotes"] / counts["left_quotes"] if counts["left_quotes"] else np.nan,
                     "right_coverage": counts["matched_quotes"] / counts["right_quotes"] if counts["right_quotes"] else np.nan,
                     "left_filtered_iv_coverage": counts["matched_filtered_iv_quotes"] / counts["left_filtered_quotes"]
                     if counts["left_filtered_quotes"] else np.nan,
                     "right_filtered_iv_coverage": counts["matched_filtered_iv_quotes"] / counts["right_filtered_quotes"]
                     if counts["right_filtered_quotes"] else np.nan,
                     "median_absolute_mid_difference": float(np.median(mids)) if len(mids) else np.nan,
                     "median_absolute_iv_difference": float(np.median(ivs)) if len(ivs) else np.nan})
    return pd.DataFrame(rows)
