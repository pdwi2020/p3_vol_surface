"""Exogenous Treasury zero curve used to discount option quotes.

FRED constant-maturity yields are quoted on an investment (bond-equivalent)
basis in percent, so they are converted to continuously compounded rates as
``2*log(1 + y/2)``. Treating a par yield as a zero rate leaves a few basis
points of curve error at the long end, which is two orders of magnitude below
the put-call parity slope bias this curve exists to avoid.

Rates are interpolated linearly in maturity on the continuously compounded
rate and held flat outside the quoted pillars. A date with no observation
reuses the most recent earlier curve for at most ``max_age_days`` calendar
days, matching the forward estimator's fallback discipline; it is never
carried further and never interpolated from a later date.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# FRED series identifier -> pillar maturity in years.
PILLARS: dict[str, float] = {
    "DGS1MO": 1 / 12,
    "DGS3MO": 0.25,
    "DGS6MO": 0.5,
    "DGS1": 1.0,
    "DGS2": 2.0,
    "DGS5": 5.0,
}
MAX_AGE_DAYS = 4
# Recorded in the filtered-cache manifest and asserted by the research stages,
# so the two sides cannot drift apart silently.
DISCOUNT_SOURCE = "treasury_curve"


def load_zero_curve(path, *, pillars: dict[str, float] | None = None) -> pd.DataFrame:
    """Return continuously compounded zero rates indexed by date, columns in years."""
    pillars = dict(PILLARS if pillars is None else pillars)
    raw = pd.read_parquet(path)
    if "date" not in raw:
        raise ValueError("The rate file must carry a date column.")
    missing = [name for name in pillars if name not in raw.columns]
    if missing:
        raise ValueError(f"The rate file is missing pillars: {sorted(missing)}")
    frame = raw[["date", *pillars]].copy()
    frame["date"] = pd.to_datetime(frame.date).dt.normalize()
    if frame.date.isna().any() or frame.date.duplicated().any():
        raise ValueError("Rate dates must be valid and unique.")
    frame = frame.sort_values("date").set_index("date")
    percent = frame.apply(pd.to_numeric, errors="coerce")
    percent = percent.where(np.isfinite(percent) & (percent > -5) & (percent < 25))
    with np.errstate(invalid="ignore"):
        continuous = 2.0 * np.log1p(percent / 200.0)
    continuous.columns = [float(pillars[name]) for name in percent.columns]
    return continuous.reindex(columns=sorted(continuous.columns))


class ZeroCurve:
    """Date-keyed zero curve with a bounded stale-date fallback."""

    def __init__(self, curve: pd.DataFrame, *, max_age_days: int = MAX_AGE_DAYS):
        if curve.empty or not len(curve.columns):
            raise ValueError("A nonempty zero curve is required.")
        if max_age_days < 0:
            raise ValueError("max_age_days must be nonnegative.")
        self._maturities = np.asarray(curve.columns, dtype=float)
        if not np.all(np.diff(self._maturities) > 0):
            raise ValueError("Curve maturities must be strictly increasing.")
        self._values = curve.to_numpy(dtype=float)
        self._dates = pd.DatetimeIndex(curve.index)
        self._max_age_days = int(max_age_days)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self._dates

    def _row(self, date) -> tuple[np.ndarray | None, int]:
        """Most recent curve at or before ``date`` within the age limit."""
        stamp = pd.Timestamp(date).normalize()
        position = int(self._dates.searchsorted(stamp, side="right")) - 1
        if position < 0:
            return None, -1
        age = int((stamp - self._dates[position]).days)
        if age > self._max_age_days:
            return None, age
        row = self._values[position]
        return (row, age) if np.isfinite(row).any() else (None, age)

    def rate(self, date, ttm) -> dict:
        """Continuously compounded zero rate for one date and maturity."""
        tenor = float(ttm)
        row, age = self._row(date)
        if row is None:
            return {"rate": np.nan, "discount_factor": np.nan, "curve_age_days": age if age >= 0 else None,
                    "rate_status": "missing_curve" if age < 0 else "stale_curve"}
        if not np.isfinite(tenor) or tenor <= 0:
            return {"rate": np.nan, "discount_factor": np.nan, "curve_age_days": age,
                    "rate_status": "invalid_maturity"}
        finite = np.isfinite(row)
        value = float(np.interp(tenor, self._maturities[finite], row[finite]))
        discount = float(np.exp(-value * tenor))
        return {"rate": value, "discount_factor": discount, "curve_age_days": age, "rate_status": "ok"}
