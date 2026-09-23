"""Historical quote schema and explicit spot-reference provenance."""

from __future__ import annotations

import numpy as np
import pandas as pd

QUOTE_COLUMNS = ["date", "underlier", "expiration", "dte", "option_type", "strike", "bid", "ask", "mid",
                 "vendor_iv", "volume", "open_interest", "spot", "spot_source", "spot_proxy_dte", "source"]


def normalize_quotes(frame: pd.DataFrame, *, source: str) -> pd.DataFrame:
    frame = frame.copy()
    for name in ("date", "expiration"):
        frame[name] = pd.to_datetime(frame[name].astype(str).str.strip(), errors="coerce").dt.normalize()
    if frame.date.isna().any():
        raise ValueError("Quote dates must be valid.")
    frame["underlier"] = frame.get("underlier", pd.Series("SPY", index=frame.index)).astype(str).str.strip().str.upper()
    frame["option_type"] = frame.option_type.astype(str).str.strip().str.lower().replace({"c": "call", "p": "put"})
    for name in ("strike", "bid", "ask", "vendor_iv", "volume", "open_interest", "spot", "spot_proxy_dte"):
        values = frame[name] if name in frame else pd.Series(np.nan, index=frame.index)
        frame[name] = pd.to_numeric(values, errors="coerce").astype(float)
        frame.loc[~np.isfinite(frame[name]), name] = np.nan
    frame["dte"] = (frame.expiration - frame.date).dt.days.astype(float)
    frame["mid"] = (frame.bid + frame.ask) / 2
    frame["source"] = source
    frame["spot_source"] = frame.get("spot_source", pd.Series("missing", index=frame.index)).astype(str)
    return frame[QUOTE_COLUMNS].reset_index(drop=True)


def short_expiry_reference(day: pd.DataFrame) -> tuple[float, float]:
    """Near-expiry parity forward used only to center the paired-strike band.

    This is not an observed underlying close. Use at most seven calendar
    days, fit five or more near-ATM pairs, and retain the proxy's maturity.
    Neither vendor volatility nor a future observation enters the estimate.
    """
    valid = (day.dte.between(0, 7) & (day.bid > 0) & (day.ask >= day.bid)
             & ((day.ask - day.bid) / day.mid).between(0, 0.5) & (day.strike > 0))
    for dte, group in day.loc[valid].groupby("dte", sort=True):
        pairs = group.pivot_table(index="strike", columns="option_type", values="mid", aggfunc="median")
        pairs = pairs.reindex(columns=["call", "put"]).dropna()
        if len(pairs) < 5:
            continue
        cp = pairs.call - pairs.put
        center = float(cp.abs().idxmin())
        pairs = pairs.loc[pairs.index.to_series().between(center * 0.9, center * 1.1)]
        if len(pairs) < 5:
            continue
        strikes = pairs.index.to_numpy(dtype=float)
        difference = (pairs.call - pairs.put).to_numpy()
        centered = strikes - strikes.mean()
        discount = -float(np.dot(centered, difference - difference.mean()) / np.dot(centered, centered))
        forward = float(difference.mean() / discount + strikes.mean()) if discount > 0 else np.nan
        if 0.9 < discount <= 1.001 and np.isfinite(forward) and abs(np.log(forward / center)) < 0.1:
            return forward, float(dte)
    return np.nan, np.nan


def attach_spot(day: pd.DataFrame, observed: dict) -> pd.DataFrame:
    day = day.copy()
    date = pd.Timestamp(day.date.iloc[0])
    available = day.spot.where(day.spot > 0).dropna()
    if not available.empty:
        spot, source, dte = float(available.median()), "chain", np.nan
    elif date in observed:
        spot, source = observed[date]
        dte = np.nan
    else:
        spot, dte = short_expiry_reference(day)
        source = "short_expiry_forward_proxy" if np.isfinite(spot) else "missing"
    day["spot"], day["spot_source"], day["spot_proxy_dte"] = spot, source, dte
    return day
