"""Chunked optionsDX wide-to-long conversion, including calls and puts."""

from pathlib import Path

import pandas as pd

from p3.data.quotes import normalize_quotes
from p3.data.storage import csv_days, write_days


def clean_column(name: str) -> str:
    return name.strip().strip("[]").strip().upper()


def normalize_optionsdx(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.rename(columns=clean_column)
    frames = []
    for prefix, side in (("C", "call"), ("P", "put")):
        columns = {"QUOTE_DATE": "date", "EXPIRE_DATE": "expiration", "UNDERLYING_LAST": "spot",
                   "STRIKE": "strike", f"{prefix}_BID": "bid", f"{prefix}_ASK": "ask",
                   f"{prefix}_IV": "vendor_iv", f"{prefix}_VOLUME": "volume",
                   f"{prefix}_OPEN_INTEREST": "open_interest"}
        frame = raw[[name for name in columns if name in raw]].rename(columns=columns).copy()
        frame["option_type"] = side
        frame["spot_source"] = "optionsdx_underlying_last"
        frames.append(normalize_quotes(frame, source="optionsdx"))
    return pd.concat(frames, ignore_index=True)


def build_optionsdx_cache(path: Path, destination: Path, *, chunksize=100_000) -> dict:
    header = pd.read_csv(path, nrows=0).columns
    date_column = next(name for name in header if clean_column(name) == "QUOTE_DATE")
    names = {"QUOTE_DATE", "EXPIRE_DATE", "UNDERLYING_LAST", "STRIKE"}
    names.update(f"{prefix}_{field}" for prefix in ("C", "P") for field in ("BID", "ASK", "IV", "VOLUME", "OPEN_INTEREST"))
    days = csv_days(path, usecols=lambda name: clean_column(name) in names,
                    chunksize=chunksize, date_column=date_column)
    report = write_days((normalize_optionsdx(day) for day in days), destination)
    report["input_rows"] = report["rows"] // 2
    return report
