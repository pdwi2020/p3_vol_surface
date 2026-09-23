"""Atomic parquet caches and date-level access without whole-file reads."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


@contextmanager
def atomic_path(destination: Path):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, prefix=destination.name + ".", suffix=".partial", delete=False) as f:
        temporary = Path(f.name)
    try:
        yield temporary
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(value: dict, destination: Path):
    with atomic_path(destination) as temporary:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_frame(frame: pd.DataFrame, destination: Path):
    with atomic_path(destination) as temporary:
        frame.to_parquet(temporary, index=False)


def write_days(days, destination: Path, *, schema=None) -> dict:
    """Write one date per row group; preserve missing values and invalid quotes."""
    rows = 0
    dates, expiries = set(), set()
    with atomic_path(destination) as temporary:
        writer = None
        try:
            if schema is not None:
                writer = pq.ParquetWriter(temporary, schema, compression="zstd")
            for day in days:
                if day.empty:
                    continue
                if day.date.nunique() != 1 or day.date.isna().any():
                    raise ValueError("Each cache row group must contain exactly one valid date.")
                table = pa.Table.from_pandas(day, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
                writer.write_table(table.cast(writer.schema), row_group_size=len(day))
                rows += len(day)
                dates.update(day.date)
                if "expiration" in day:
                    expiries.update(day.expiration.dropna())
        finally:
            if writer is not None:
                writer.close()
        if writer is None:
            raise ValueError("Cannot create an empty historical cache.")
    return {"rows": rows, "dates": len(dates), "expiries": len(expiries),
            "first_date": str(min(dates).date()) if dates else None,
            "last_date": str(max(dates).date()) if dates else None}


class DailyParquet:
    """Index date row-group statistics, then read only the requested day."""

    def __init__(self, paths):
        self.files = {Path(path): pq.ParquetFile(path) for path in paths}
        self.groups = {}
        for path, file in self.files.items():
            index = file.schema_arrow.names.index("date")
            for number in range(file.num_row_groups):
                stats = file.metadata.row_group(number).column(index).statistics
                if stats is None or stats.min != stats.max or stats.null_count:
                    raise ValueError("Cache requires non-null single-date row groups.")
                date = pd.Timestamp(stats.min)
                self.groups.setdefault(date, []).append((path, number))

    @property
    def dates(self):
        return sorted(self.groups)

    def read(self, date, columns=None):
        groups = self.groups[pd.Timestamp(date)]
        return pd.concat([self.files[path].read_row_group(number, columns=columns, use_threads=False).to_pandas(
            use_threads=False) for path, number in groups], ignore_index=True)


def csv_days(path: Path, *, usecols=None, chunksize=100_000, date_column="date"):
    """Yield contiguous date blocks, retaining a boundary day between chunks."""
    tail = None
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize, low_memory=False):
        chunk[date_column] = pd.to_datetime(chunk[date_column].astype(str).str.strip())
        if tail is not None:
            chunk = pd.concat([tail, chunk], ignore_index=True)
        dates = chunk[date_column].dt.normalize()
        last = dates.iloc[-1]
        tail = chunk.loc[dates.eq(last)].copy()
        for _, day in chunk.loc[dates.ne(last)].groupby(dates, sort=False):
            yield day.reset_index(drop=True)
    if tail is not None:
        yield tail.reset_index(drop=True)
