"""Daily VIX observations in index points, with holidays left missing."""

from pathlib import Path

import numpy as np
import pandas as pd

from p3.data.storage import write_frame


def build_vix_cache(path: Path, destination: Path) -> dict:
    raw = pd.read_parquet(path)
    daily = raw[["date", "value"]].rename(columns={"value": "vix"}).copy()
    daily["date"] = pd.to_datetime(daily.date).dt.normalize()
    daily["vix"] = pd.to_numeric(daily.vix, errors="coerce")
    if daily.date.isna().any() or daily.date.duplicated().any():
        raise ValueError("VIX dates must be valid and unique.")
    daily.loc[~np.isfinite(daily.vix) | (daily.vix <= 0), "vix"] = np.nan
    daily = daily.sort_values("date").reset_index(drop=True)
    daily["annualized_variance"] = (daily.vix / 100)**2
    write_frame(daily, destination)
    return {"input_rows": len(raw), "rows": len(daily), "dates": len(daily),
            "valid_observations": int(daily.vix.notna().sum()), "missing_observations": int(daily.vix.isna().sum()),
            "first_date": str(daily.date.min().date()), "last_date": str(daily.date.max().date())}
