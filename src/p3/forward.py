"""Put–call parity forwards and discounts, with a causal short-age fallback.

Parity is a European approximation for American SPY contracts. Exercise
premia and dividends can bias estimates even when the sanity bounds pass.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def fit_parity_forward(quotes: pd.DataFrame, *, min_pairs=5, spot_band=0.1,
                       max_relative_spread=0.5) -> dict:
    """Fit C-P = DF*(F-K) on distinct paired strikes near the current spot."""
    spot = float(quotes["spot"].median())
    ttm = float(quotes["ttm"].iloc[0])
    result = {"forward": np.nan, "discount_factor": np.nan, "rate": np.nan,
              "carry": np.nan, "dividend_yield": np.nan, "pair_count": 0,
              "parity_rmse": np.nan, "forward_status": "insufficient_pairs"}
    if not np.isfinite(spot) or spot <= 0 or not np.isfinite(ttm) or ttm <= 0:
        result["forward_status"] = "invalid_input"
        return result
    mid = (quotes["bid"] + quotes["ask"]) / 2
    mask = (quotes["strike"].between(spot * (1 - spot_band), spot * (1 + spot_band))
            & quotes["option_type"].isin(["call", "put"]) & (quotes["bid"] > 0)
            & (quotes["ask"] >= quotes["bid"]) & np.isfinite(mid)
            & (((quotes["ask"] - quotes["bid"]) / mid) <= max_relative_spread))
    paired = quotes.loc[mask, ["strike", "option_type"]].assign(mid=mid.loc[mask]).pivot_table(
        index="strike", columns="option_type", values="mid", aggfunc="median")
    paired = paired.reindex(columns=["call", "put"]).dropna()
    result["pair_count"] = len(paired)
    if len(paired) < min_pairs:
        return result
    strikes = paired.index.to_numpy(dtype=float)
    cp = (paired["call"] - paired["put"]).to_numpy(dtype=float)
    centered = strikes - strikes.mean()
    discount = -float(np.dot(centered, cp - cp.mean()) / np.dot(centered, centered))
    forward = float(cp.mean() / discount + strikes.mean()) if discount > 0 else np.nan
    if not (0.9 < discount <= 1.001 and np.isfinite(forward)
            and forward > 0 and abs(np.log(forward / spot)) < 0.1):
        result["forward_status"] = "invalid_fit"
        return result
    rate = -np.log(discount) / ttm
    carry = np.log(forward / spot) / ttm
    result.update(forward=forward, discount_factor=discount, rate=float(rate),
                  carry=float(carry), dividend_yield=float(rate - carry),
                  parity_rmse=float(np.sqrt(np.mean((cp - discount * (forward - strikes))**2))),
                  forward_status="parity")
    return result


def estimate_forwards(panel: pd.DataFrame, *, min_pairs=5, spot_band=0.1,
                      max_relative_spread=0.5, max_age_days=4) -> pd.DataFrame:
    """Estimate per underlier/date/expiry without using future observations.

    With fewer than five pairs, reuse the previous observed date's same-expiry
    parity carry and rate, at most four calendar days old (weekends/holidays).
    Fallbacks do not seed another fallback. Invalid fitted discounts are rejected.
    Both rates are needed to roll forward F and DF to the new maturity.
    """
    keys = ["underlier", "date", "expiration"]
    rows = []
    for underlier, symbol_panel in panel.groupby("underlier", sort=True):
        previous_date = None
        previous_fits = {}
        for date, day in symbol_panel.groupby("date", sort=True):
            current_fits = {}
            for expiration, smile in day.groupby("expiration", sort=True):
                result = fit_parity_forward(smile, min_pairs=min_pairs, spot_band=spot_band,
                                            max_relative_spread=max_relative_spread)
                previous = previous_fits.get(expiration)
                if (result["forward_status"] == "insufficient_pairs" and previous is not None
                        and previous_date is not None and 0 < (date - previous_date).days <= max_age_days):
                    ttm = float(smile["ttm"].iloc[0])
                    spot = float(smile["spot"].median())
                    forward = spot * np.exp(previous["carry"] * ttm)
                    discount = np.exp(-previous["rate"] * ttm)
                    if (spot > 0 and 0.9 < discount <= 1.001 and np.isfinite(forward)
                            and abs(np.log(forward / spot)) < 0.1):
                        result.update(forward=float(forward), discount_factor=float(discount),
                                      rate=previous["rate"], carry=previous["carry"],
                                      dividend_yield=previous["dividend_yield"],
                                      forward_status="previous_day")
                if result["forward_status"] == "parity":
                    current_fits[expiration] = result
                rows.append(dict(zip(keys, (underlier, date, expiration)), **result))
            previous_date, previous_fits = date, current_fits
    columns = keys + ["forward", "discount_factor", "rate", "carry", "dividend_yield",
                      "pair_count", "parity_rmse", "forward_status"]
    return pd.DataFrame(rows, columns=columns)
