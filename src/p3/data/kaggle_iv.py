"""Stream JSON day arrays; never materialize an annual file in memory."""

from pathlib import Path

import ijson
import pandas as pd

from p3.data.quotes import attach_spot, normalize_quotes
from p3.data.storage import write_days


def iter_kaggle_days(path: Path, observed_spot: dict | None = None):
    previous = None
    with Path(path).open("rb") as stream:
        for contracts in ijson.items(stream, "item"):
            if not contracts:
                continue
            raw = pd.DataFrame(contracts).rename(columns={
                "symbol": "underlier", "type": "option_type", "implied_volatility": "vendor_iv"})
            for name in ("underlying_price", "underlying_close", "underlying_last"):
                if "spot" not in raw and name in raw:
                    raw["spot"] = raw[name]
            day = normalize_quotes(raw, source="kaggle_iv")
            if day.date.nunique() != 1:
                raise ValueError("A JSON day array contains multiple dates.")
            date = day.date.iloc[0]
            if previous is not None and date <= previous:
                raise ValueError("JSON dates must be strictly increasing.")
            previous = date
            yield attach_spot(day, observed_spot or {})


def build_kaggle_cache(path: Path, destination: Path, observed_spot: dict | None = None) -> dict:
    return write_days(iter_kaggle_days(path, observed_spot), destination)
