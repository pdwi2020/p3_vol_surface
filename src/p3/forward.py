"""Put-call parity forwards, with the discount factor taken from a rate curve.

SPY options are American. The early-exercise premium on the in-the-money leg
grows with the strike, which steepens the fitted slope of ``C - P`` against
``K`` and biases a jointly estimated discount factor upward. On real 2019
chains that bias reaches +1.8 discount-factor points at 65 DTE and puts every
estimate under roughly 200 DTE above one, which is economically impossible.

``fit_curve_forward`` therefore takes the discount factor from an exogenous
Treasury curve and estimates only the forward, following the Cboe VIX rule:
``F = K* + (C - P)/DF`` at the strike ``K*`` minimizing ``abs(C - P)``, where
the early-exercise premium is smallest. A mean over the nearest paired strikes
is reported as a cross-check, and their spread is the acceptance test. One
free parameter cannot absorb a slope bias, which is the point.

``fit_parity_forward`` keeps the two-parameter fit. It is no longer used for
research forwards; its discount factor is published as a diagnostic so the
American-exercise bias is a measured quantity rather than an assertion.

The implied dividend yield ``q = r - log(F/S)/T`` is recorded but never
filtered on: at short maturity the ``1/T`` factor amplifies the gap between
the option snapshot time and the spot reference time into tens of percent, so
a plausibility band on ``q`` would reject the short end for a reason unrelated
to forward quality. Only maturities beyond six months carry a meaningful ``q``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SUCCESS_STATUSES = ("parity", "curve_parity", "previous_day")
ATM_PAIR_COUNT = 5
MAX_FORWARD_DISPERSION = 0.005


def _paired_mids(quotes, *, spot, spot_band, max_relative_spread):
    """Distinct strikes near the spot reference quoting both a call and a put."""
    mid = (quotes["bid"] + quotes["ask"]) / 2
    mask = (quotes["strike"].between(spot * (1 - spot_band), spot * (1 + spot_band))
            & quotes["option_type"].isin(["call", "put"]) & (quotes["bid"] > 0)
            & (quotes["ask"] >= quotes["bid"]) & np.isfinite(mid)
            & (((quotes["ask"] - quotes["bid"]) / mid) <= max_relative_spread))
    paired = quotes.loc[mask, ["strike", "option_type"]].assign(mid=mid.loc[mask]).pivot_table(
        index="strike", columns="option_type", values="mid", aggfunc="median")
    return paired.reindex(columns=["call", "put"]).dropna()


def _parity_discount(paired):
    """Two-parameter slope estimate, retained only as a bias diagnostic."""
    if len(paired) < 2:
        return np.nan
    strikes = paired.index.to_numpy(dtype=float)
    difference = (paired["call"] - paired["put"]).to_numpy(dtype=float)
    centered = strikes - strikes.mean()
    denominator = float(np.dot(centered, centered))
    if denominator <= 0:
        return np.nan
    return -float(np.dot(centered, difference - difference.mean()) / denominator)


def _empty_result(status):
    return {"forward": np.nan, "discount_factor": np.nan, "rate": np.nan, "carry": np.nan,
            "dividend_yield": np.nan, "pair_count": 0, "parity_rmse": np.nan,
            "forward_status": status, "forward_cboe": np.nan, "forward_mean": np.nan,
            "forward_dispersion": np.nan, "atm_strike": np.nan, "atm_pair_count": 0,
            "discount_factor_parity": np.nan, "curve_age_days": np.nan}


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
    paired = _paired_mids(quotes, spot=spot, spot_band=spot_band,
                          max_relative_spread=max_relative_spread)
    result["pair_count"] = len(paired)
    if len(paired) < min_pairs:
        return result
    strikes = paired.index.to_numpy(dtype=float)
    cp = (paired["call"] - paired["put"]).to_numpy(dtype=float)
    discount = _parity_discount(paired)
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


def fit_curve_forward(quotes: pd.DataFrame, *, discount_factor, rate, min_pairs=5,
                      spot_band=0.1, max_relative_spread=0.5, atm_pairs=ATM_PAIR_COUNT,
                      max_dispersion=MAX_FORWARD_DISPERSION, curve_age_days=np.nan) -> dict:
    """Estimate the forward alone, with the discount factor held exogenous."""
    if atm_pairs < 2 or max_dispersion <= 0:
        raise ValueError("At least two ATM pairs and a positive dispersion limit are required.")
    spot = float(quotes["spot"].median())
    ttm = float(quotes["ttm"].iloc[0])
    result = _empty_result("insufficient_pairs")
    result["curve_age_days"] = curve_age_days
    if not np.isfinite(spot) or spot <= 0 or not np.isfinite(ttm) or ttm <= 0:
        result["forward_status"] = "invalid_input"
        return result
    if not np.isfinite(discount_factor) or not 0 < discount_factor <= 1.001 or not np.isfinite(rate):
        result["forward_status"] = "missing_rate"
        return result
    paired = _paired_mids(quotes, spot=spot, spot_band=spot_band,
                          max_relative_spread=max_relative_spread)
    result["pair_count"] = len(paired)
    result["discount_factor_parity"] = _parity_discount(paired)
    if len(paired) < min_pairs:
        return result
    difference = paired["call"] - paired["put"]
    atm_strike = float(difference.abs().idxmin())
    order = (paired.index.to_series() - atm_strike).abs().sort_values(kind="stable").index[:atm_pairs]
    near = paired.loc[order].sort_index()
    strikes = near.index.to_numpy(dtype=float)
    per_strike = strikes + (near["call"] - near["put"]).to_numpy(dtype=float) / discount_factor
    forward_cboe = float(atm_strike + difference.loc[atm_strike] / discount_factor)
    forward_mean = float(np.mean(per_strike))
    dispersion = float(np.max(np.abs(per_strike - forward_mean)))
    result.update(forward_cboe=forward_cboe, forward_mean=forward_mean,
                  forward_dispersion=dispersion, atm_strike=atm_strike,
                  atm_pair_count=len(near))
    if not np.isfinite(forward_cboe) or forward_cboe <= 0 or not np.isfinite(dispersion):
        result["forward_status"] = "invalid_fit"
        return result
    if dispersion > max_dispersion * spot:
        result["forward_status"] = "inconsistent_pairs"
        return result
    if abs(np.log(forward_cboe / spot)) >= 0.1:
        result["forward_status"] = "invalid_fit"
        return result
    carry = np.log(forward_cboe / spot) / ttm
    result.update(forward=forward_cboe, discount_factor=float(discount_factor), rate=float(rate),
                  carry=float(carry), dividend_yield=float(rate - carry),
                  parity_rmse=float(np.sqrt(np.mean(
                      ((near["call"] - near["put"]).to_numpy(dtype=float)
                       - discount_factor * (forward_cboe - strikes))**2))),
                  forward_status="curve_parity")
    return result


def estimate_forwards(panel: pd.DataFrame, *, curve=None, min_pairs=5, spot_band=0.1,
                      max_relative_spread=0.5, max_age_days=4,
                      atm_pairs=ATM_PAIR_COUNT,
                      max_dispersion=MAX_FORWARD_DISPERSION) -> pd.DataFrame:
    """Estimate per underlier/date/expiry without using future observations.

    With a ``curve``, the discount factor is exogenous and only the forward is
    fitted. Without one, the legacy two-parameter parity fit is used, which is
    retained for the synthetic fixture and snapshot paths.

    Any unsuccessful fit may reuse the previous observed date's same-expiry
    carry and rate, at most ``max_age_days`` calendar days old. Fallbacks do
    not seed another fallback, and both rates are needed to roll F and DF to
    the new maturity.
    """
    keys = ["underlier", "date", "expiration"]
    extra = ["forward_cboe", "forward_mean", "forward_dispersion", "atm_strike",
             "atm_pair_count", "discount_factor_parity", "curve_age_days"]
    rows = []
    for underlier, symbol_panel in panel.groupby("underlier", sort=True):
        previous_date = None
        previous_fits = {}
        for date, day in symbol_panel.groupby("date", sort=True):
            current_fits = {}
            for expiration, smile in day.groupby("expiration", sort=True):
                ttm = float(smile["ttm"].iloc[0])
                if curve is None:
                    result = fit_parity_forward(smile, min_pairs=min_pairs, spot_band=spot_band,
                                                max_relative_spread=max_relative_spread)
                else:
                    quoted = curve.rate(date, ttm)
                    result = fit_curve_forward(
                        smile, discount_factor=quoted["discount_factor"], rate=quoted["rate"],
                        min_pairs=min_pairs, spot_band=spot_band,
                        max_relative_spread=max_relative_spread, atm_pairs=atm_pairs,
                        max_dispersion=max_dispersion,
                        curve_age_days=quoted["curve_age_days"]
                        if quoted["curve_age_days"] is not None else np.nan)
                previous = previous_fits.get(expiration)
                if (result["forward_status"] not in SUCCESS_STATUSES and previous is not None
                        and previous_date is not None
                        and 0 < (date - previous_date).days <= max_age_days):
                    spot = float(smile["spot"].median())
                    forward = spot * np.exp(previous["carry"] * ttm)
                    discount = np.exp(-previous["rate"] * ttm)
                    if (spot > 0 and 0.9 < discount <= 1.001 and np.isfinite(forward)
                            and abs(np.log(forward / spot)) < 0.1):
                        result.update(forward=float(forward), discount_factor=float(discount),
                                      rate=previous["rate"], carry=previous["carry"],
                                      dividend_yield=previous["dividend_yield"],
                                      forward_status="previous_day")
                if result["forward_status"] in ("parity", "curve_parity"):
                    current_fits[expiration] = result
                rows.append(dict(zip(keys, (underlier, date, expiration)), **result))
            previous_date, previous_fits = date, current_fits
    columns = keys + ["forward", "discount_factor", "rate", "carry", "dividend_yield",
                      "pair_count", "parity_rmse", "forward_status"]
    if curve is not None:
        columns += extra
    return pd.DataFrame(rows, columns=columns)
