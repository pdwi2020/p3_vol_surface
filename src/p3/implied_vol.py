"""European Black-76 prices, vegas and price-derived implied volatility.

SPY options are American. These European-equivalent IVs do not remove early
exercise premia; OTM selection reduces, but does not eliminate, that issue.
All numerical inputs broadcast to a common shape. Invalid inputs return NaN.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr


def _inputs(forward, strike, ttm, vol, discount_factor, option_type):
    side = np.char.lower(np.asarray(option_type, dtype=str))
    sign = np.where(np.isin(side, ["call", "c"]), 1.0,
                    np.where(np.isin(side, ["put", "p"]), -1.0, np.nan))
    return np.broadcast_arrays(*[np.asarray(x, dtype=float) for x in
                                 (forward, strike, ttm, vol, discount_factor, sign)])


def black76_price(*, forward, strike, ttm, vol, option_type="call", discount_factor=1.0):
    """Discounted option price; zero time or volatility gives intrinsic value."""
    f, k, t, v, df, sign = _inputs(forward, strike, ttm, vol, discount_factor, option_type)
    valid = (np.isfinite(f + k + t + v + df + sign) & (f > 0) & (k > 0)
             & (t >= 0) & (v >= 0) & (df > 0))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        stdev = v * np.sqrt(t)
        d1 = np.log(f / k) / stdev + stdev / 2
        d2 = d1 - stdev
        otm = np.where(k >= f, f * ndtr(d1) - k * ndtr(d2),
                       k * ndtr(-d2) - f * ndtr(-d1))
        intrinsic = np.maximum(sign * (f - k), 0.0)
        price = df * (np.maximum(otm, 0.0) + intrinsic)
    price = np.where(stdev == 0, df * intrinsic, price)
    return np.where(valid, price, np.nan)


def black76_vega(*, forward, strike, ttm, vol, discount_factor=1.0):
    """Derivative of price with respect to unit volatility, not one vol point."""
    f, k, t, v, df, _ = _inputs(forward, strike, ttm, vol, discount_factor, "call")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        d1 = np.log(f / k) / (v * np.sqrt(t)) + v * np.sqrt(t) / 2
        value = df * f * np.sqrt(t) * np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi)
    valid = np.isfinite(f + k + t + v + df) & (f > 0) & (k > 0) & (t > 0) & (v > 0) & (df > 0)
    return np.where(valid, value, np.nan)


def implied_volatility(*, price, forward, strike, ttm, option_type="call",
                       discount_factor=1.0, max_vol=16.0, atol=1e-12, maxiter=100):
    """Vectorized bracket expansion and bisection of Black-76 mid-prices.

    Strict intrinsic/upper bounds exclude prices with no unique finite IV.
    Nonconvergent or unbracketed roots return NaN, never a boundary estimate.
    ``max_vol`` bounds annualized volatility; ``atol`` is a volatility tolerance.
    """
    if not np.isfinite(max_vol) or max_vol <= 0 or atol <= 0 or maxiter < 1:
        raise ValueError("Positive finite solver limits are required.")
    f, k, t, p, df, sign = _inputs(forward, strike, ttm, price, discount_factor, option_type)
    side = np.where(sign == 1, "call", "put")
    intrinsic = df * np.maximum(sign * (f - k), 0.0)
    upper = df * np.where(sign == 1, f, k)
    valid = (np.isfinite(f + k + t + p + df + sign) & (f > 0) & (k > 0)
             & (t > 0) & (df > 0) & (p > intrinsic) & (p < upper))
    lo = np.zeros(f.shape)
    hi = np.full(f.shape, min(1.0, max_vol))
    def prices(vol):
        return black76_price(forward=f, strike=k, ttm=t, vol=vol,
                             discount_factor=df, option_type=side)
    while True:
        expand = valid & (prices(hi) < p) & (hi < max_vol)
        if not np.any(expand):
            break
        hi = np.where(expand, np.minimum(2 * hi, max_vol), hi)
    valid &= prices(hi) >= p
    for _ in range(maxiter):
        active = valid & ((hi - lo) > atol)
        if not np.any(active):
            break
        mid = (lo + hi) / 2
        below = prices(mid) < p
        lo = np.where(active & below, mid, lo)
        hi = np.where(active & ~below, mid, hi)
    return np.where(valid & ((hi - lo) <= atol), (lo + hi) / 2, np.nan)


def filter_otm_quotes(panel, *, max_relative_spread=0.5, min_dte=7,
                      max_dte=730, vega_floor=1e-6):
    """Select liquid OTM quotes and recompute IV, ignoring all vendor IVs."""
    if max_relative_spread <= 0 or min_dte <= 0 or max_dte < min_dte or vega_floor < 0:
        raise ValueError("Invalid quote filter thresholds.")
    df = panel.copy()
    df["mid"] = (df["bid"] + df["ask"]) / 2
    df["ttm"] = df["dte"] / 365.0
    df["relative_spread"] = (df["ask"] - df["bid"]) / df["mid"]
    otm = ((df["option_type"].eq("put") & (df["strike"] < df["forward"]))
           | (df["option_type"].eq("call") & (df["strike"] >= df["forward"])))
    valid = (otm & (df["bid"] > 0) & (df["ask"] >= df["bid"])
             & df["relative_spread"].between(0, max_relative_spread)
             & df["dte"].between(min_dte, max_dte))
    df = df.loc[valid].copy()
    df["implied_vol"] = implied_volatility(
        price=df["mid"], forward=df["forward"], strike=df["strike"], ttm=df["ttm"],
        option_type=df["option_type"], discount_factor=df["discount_factor"])
    df["vega"] = black76_vega(forward=df["forward"], strike=df["strike"], ttm=df["ttm"],
                              vol=df["implied_vol"], discount_factor=df["discount_factor"])
    df = df.loc[np.isfinite(df["implied_vol"]) & (df["vega"] >= vega_floor)].copy()
    df["log_moneyness"] = np.log(df["strike"] / df["forward"])
    df["total_variance"] = df["implied_vol"]**2 * df["ttm"]
    return df
