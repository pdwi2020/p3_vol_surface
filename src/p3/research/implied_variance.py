"""Registered finite-strike SPY variance strips; not an SPX VIX replication."""

from __future__ import annotations

import numpy as np
import pandas as pd

from p3.forward import SUCCESS_STATUSES
from p3.implied_vol import black76_price, black76_vega, implied_volatility
from p3.svi_calibration import SVI_PARAMETER_NAMES, svi_total_variance

VARIANTS = ("observed", "svi_filled")
MAX_ADDED_POINTS = 2000


def discrete_variance(strikes, prices, *, forward, discount_factor, dte, k0):
    """Cboe-style delta-K quadrature with one-sided endpoint widths."""
    k, q = np.asarray(strikes, dtype=float), np.asarray(prices, dtype=float)
    if (k.ndim != 1 or q.shape != k.shape or len(k) < 7
            or not np.isfinite(k).all() or not np.isfinite(q).all()
            or np.any(k <= 0) or np.any(q <= 0) or np.any(np.diff(k) <= 0)
            or not np.isfinite([forward, discount_factor, dte, k0]).all()
            or forward <= 0 or discount_factor <= 0 or not 7 <= dte <= 60
            or k0 not in k or k0 > forward
            or np.sum(k < k0) < 2 or np.sum(k > k0) < 2):
        return {"status": "invalid_strip", "variance": None}
    widths = np.r_[k[1] - k[0], (k[2:] - k[:-2]) / 2, k[-1] - k[-2]]
    integral = 2 * np.sum(widths * q / (discount_factor * k**2)) / (dte / 365)
    correction = (forward / k0 - 1)**2 / (dte / 365)
    value = float(integral - correction)
    status = "ok" if np.isfinite(value) and value >= 0 else "invalid_integral"
    return {"status": status, "variance": value if status == "ok" else None,
            "integral": float(integral), "correction": float(correction)}


def observed_strip(quotes, *, forward, discount_factor, dte):
    """Require both quality-screened K0 sides; never move K0 past a bad pair."""
    if (not np.isfinite([forward, discount_factor, dte]).all() or forward <= 0
            or not 0.9 < discount_factor <= 1.001 or not 7 <= dte <= 60):
        return {"status": "invalid_forward_or_tenor"}, None
    quotes = quotes.loc[quotes.option_type.isin(["call", "put"])].copy()
    observed = quotes.loc[np.isfinite(quotes.strike) & (quotes.strike > 0), "strike"]
    below = observed[observed <= forward]
    if below.empty:
        return {"status": "missing_k0"}, None
    k0 = float(below.max())
    quotes = quotes.drop_duplicates(["strike", "option_type"], keep="last")
    quotes["mid"] = (quotes.bid + quotes.ask) / 2
    spread = (quotes.ask - quotes.bid) / quotes.mid
    selected = ((quotes.strike < k0) & quotes.option_type.eq("put")) | (
        (quotes.strike > k0) & quotes.option_type.eq("call")) | quotes.strike.eq(k0)
    valid = (selected & np.isfinite(quotes[["strike", "bid", "ask", "mid"]]).all(axis=1)
             & (quotes.strike > 0) & (quotes.bid > 0) & (quotes.ask >= quotes.bid)
             & spread.between(0, 0.5))
    quotes = quotes.loc[valid].copy()
    iv = implied_volatility(price=quotes.mid, forward=forward, strike=quotes.strike,
                            ttm=dte / 365, option_type=quotes.option_type,
                            discount_factor=discount_factor)
    vega = black76_vega(forward=forward, strike=quotes.strike, ttm=dte / 365,
                        vol=iv, discount_factor=discount_factor)
    quotes = quotes.loc[np.isfinite(iv) & (vega >= 1e-6)]
    report = {"k0": k0, "forward": float(forward), "discount_factor": float(discount_factor),
              "dte": int(dte), "added_points": 0}
    if set(quotes.loc[quotes.strike.eq(k0), "option_type"]) != {"call", "put"}:
        return {**report, "status": "invalid_k0_pair"}, None
    strip = quotes.groupby("strike", sort=True).mid.mean().reset_index()
    report.update(strike_count=len(strip), put_count=int((strip.strike < k0).sum()),
                  call_count=int((strip.strike > k0).sum()),
                  strike_min=float(strip.strike.min()), strike_max=float(strip.strike.max()),
                  log_moneyness_min=float(np.log(strip.strike.min() / forward)),
                  log_moneyness_max=float(np.log(strip.strike.max() / forward)),
                  finite_strike_truncation=True)
    report.update(discrete_variance(strip.strike, strip.mid, forward=forward,
                                   discount_factor=discount_factor, dte=dte, k0=k0))
    return report, strip


def fill_interior(strip, report, fit):
    """Merge median-spaced interior nodes, keeping observed prices unchanged."""
    if report["status"] != "ok":
        return dict(report), None
    k = strip.strike.to_numpy(dtype=float)
    spacing = float(np.median(np.diff(k)))
    intervals = (k[-1] - k[0]) / spacing
    failed = {**report, "variance": None}
    # At most len(k) grid points can coincide with original observations.
    if not np.isfinite(intervals) or intervals > len(k) + MAX_ADDED_POINTS:
        return {**failed, "status": "fill_cap_exceeded"}, None
    grid = k[0] + spacing * np.arange(1, int(np.floor(intervals)) + 1)
    grid = grid[(grid > k[0]) & (grid < k[-1])]
    positions = np.searchsorted(k, grid)
    tolerance = 1e-10 * max(1.0, abs(k[-1]))
    distances = np.minimum(abs(grid - k[positions]), abs(grid - k[positions - 1]))
    added = grid[distances > tolerance]
    if len(added) > MAX_ADDED_POINTS:
        return {**failed, "status": "fill_cap_exceeded"}, None
    if not len(added):
        return {**report, "grid_spacing": spacing}, strip.copy()
    if (fit is None or fit.get("status") != "ok" or fit.get("fit_success") is not True
            or fit.get("butterfly_pass") is not True):
        return {**failed, "status": "unavailable_svi"}, None
    params = [fit.get(name, np.nan) for name in SVI_PARAMETER_NAMES]
    if not np.isfinite(np.asarray(params, dtype=float)).all():
        return {**failed, "status": "invalid_svi"}, None
    w = svi_total_variance(np.log(added / report["forward"]), params)
    if not np.isfinite(w).all() or np.any(w <= 0):
        return {**failed, "status": "invalid_svi"}, None
    prices = black76_price(forward=report["forward"], strike=added, ttm=report["dte"] / 365,
                           vol=np.sqrt(w / (report["dte"] / 365)),
                           option_type=np.where(added < report["k0"], "put", "call"),
                           discount_factor=report["discount_factor"])
    filled = pd.concat([strip, pd.DataFrame({"strike": added, "mid": prices})]).sort_values("strike")
    result = discrete_variance(filled.strike, filled.mid, forward=report["forward"],
                               discount_factor=report["discount_factor"], dte=report["dte"], k0=report["k0"])
    return {**report, **result, "added_points": len(added), "grid_spacing": spacing,
            "strike_count": len(filled)}, filled.reset_index(drop=True)


def interpolate_thirty_day(rows):
    """Interpolate total variance between nearest valid expiries, never tails."""
    eligible = sorted((r for r in rows if r["status"] == "ok" and 7 <= r["dte"] <= 60
                       and r.get("variance") is not None and np.isfinite(r["variance"])
                       and r["variance"] >= 0), key=lambda r: r["dte"])
    near = [r for r in eligible if r["dte"] <= 30]
    far = [r for r in eligible if r["dte"] >= 30]
    if not near or not far:
        return {"status": "missing_bracket", "variance": None, "eligible_expiries": len(eligible)}
    left, right = near[-1], far[0]
    weight = 1.0 if left["dte"] == right["dte"] else (right["dte"] - 30) / (right["dte"] - left["dte"])
    value = (weight * left["dte"] * left["variance"] + (1 - weight) * right["dte"] * right["variance"]) / 30
    chosen = [left] if left["dte"] == right["dte"] else [left, right]
    return {"status": "ok", "variance": float(value), "vol_points": float(100 * np.sqrt(value)),
            "eligible_expiries": len(eligible), "near_dte": left["dte"], "far_dte": right["dte"],
            "near_weight": float(weight), "added_points": sum(r.get("added_points", 0) for r in chosen)}


def implied_variance_day(raw, forwards, fits, date):
    """Compute both variants from same-date quotes and precomputed parity/SVI."""
    date = pd.Timestamp(date)
    result = {"date": date.date().isoformat(), "source_present": not raw.empty, "expiries": []}
    if not raw.empty:
        if not pd.to_datetime(raw.date).eq(date).all() or raw.underlier.nunique() != 1:
            raise ValueError("Quotes must cover one underlier on the requested date.")
        if not forwards.empty and (not pd.to_datetime(forwards.date).eq(date).all()
                                  or forwards.duplicated(["underlier", "expiration"]).any()):
            raise ValueError("Forward estimates must be unique and same-date.")
        by_expiry = {pd.Timestamp(row["expiration"]): row for row in fits}
        if len(by_expiry) != len(fits):
            raise ValueError("Duplicate SVI expiry.")
        for expiration, quotes in raw.groupby("expiration", sort=True):
            expiration = pd.Timestamp(expiration)
            dte = (expiration - date).days
            if not 7 <= dte <= 60:
                continue
            match = forwards.loc[pd.to_datetime(forwards.expiration).eq(expiration)
                                 & forwards.underlier.eq(raw.underlier.iloc[0])] if not forwards.empty else forwards
            if match.empty or match.iloc[0].forward_status not in SUCCESS_STATUSES:
                observed, strip = {"status": "missing_forward", "variance": None, "dte": dte}, None
            else:
                fwd = match.iloc[0]
                observed, strip = observed_strip(quotes, forward=fwd.forward,
                                                 discount_factor=fwd.discount_factor, dte=dte)
            fit = by_expiry.get(expiration)
            if fit is not None and fit.get("status") == "ok":
                if (pd.Timestamp(fit["date"]) != date or fit["dte"] != dte or match.empty
                        or not np.isclose(fit["forward"], match.iloc[0].forward, rtol=1e-12, atol=0)
                        or not np.isclose(fit["discount_factor"], match.iloc[0].discount_factor, rtol=1e-12, atol=0)):
                    raise ValueError("SVI and strip forward provenance differ.")
            filled, _ = fill_interior(strip, observed, fit)
            for variant, report in zip(VARIANTS, (observed, filled), strict=True):
                result["expiries"].append({**report, "variant": variant, "dte": dte,
                                          "expiration": expiration.date().isoformat()})
    for variant in VARIANTS:
        result[variant] = interpolate_thirty_day([r for r in result["expiries"] if r["variant"] == variant])
        if raw.empty:
            result[variant]["status"] = "source_missing"
    return result


def study_tables(reports, vix):
    """Numeric daily series, expiry diagnostics and same-date comparison tables."""
    if vix.date.duplicated().any():
        raise ValueError("VIX dates must be unique.")
    daily = pd.DataFrame([{"date": pd.Timestamp(r["date"]), "source_present": r["source_present"],
                           **{f"{variant}_{name}": value for variant in VARIANTS
                              for name, value in r[variant].items()}} for r in reports])
    daily = daily.merge(vix[["date", "vix"]], on="date", how="left", validate="one_to_one")
    for variant in VARIANTS:
        name = f"{variant}_variance"
        daily[name] = pd.to_numeric(daily[name], errors="coerce")
        daily[f"{variant}_vol_points"] = 100 * np.sqrt(daily[name])
    daily["filled_minus_observed_vol_points"] = daily.svi_filled_vol_points - daily.observed_vol_points
    daily["filled_minus_observed_variance"] = daily.svi_filled_variance - daily.observed_variance
    same_bracket = pd.Series(True, index=daily.index)
    for name in ("near_dte", "far_dte"):
        observed = daily.get(f"observed_{name}", pd.Series(np.nan, index=daily.index))
        filled = daily.get(f"svi_filled_{name}", pd.Series(np.nan, index=daily.index))
        same_bracket &= observed.eq(filled)
    daily["same_variant_bracket"] = same_bracket
    expiries = pd.DataFrame([{**row, "date": pd.Timestamp(r["date"])} for r in reports for row in r["expiries"]])
    rows = []
    periods = {"full": daily, **{str(year): part for year, part in daily.groupby(daily.date.dt.year)}}
    for period, part in periods.items():
        for variant in VARIANTS:
            values = part[f"{variant}_vol_points"]
            valid = values.notna() & np.isfinite(part.vix) & (part.vix > 0)
            gap = values[valid] - part.loc[valid, "vix"]
            corr = values[valid].corr(part.loc[valid, "vix"]) if (
                valid.sum() >= 2 and values[valid].nunique() > 1 and part.loc[valid, "vix"].nunique() > 1) else np.nan
            added = part.get(f"{variant}_added_points", pd.Series(np.nan, index=part.index))
            delta = part.filled_minus_observed_vol_points.dropna()
            rows.append({"kind": "comparison", "period": period, "variant": variant,
                         "sessions": len(part), "source_dates": int(part.source_present.sum()),
                         "available": int(values.notna().sum()), "paired_vix_dates": int(valid.sum()),
                         "correlation": corr, "rmse_vol_points": float(np.sqrt(np.mean(gap**2))),
                         "mean_gap_vol_points": float(gap.mean()),
                         "filled_points_sum": int(added.sum()), "filled_points_max": added.max(),
                         "paired_variant_dates": len(delta), "fill_difference_vol_points_mean": delta.mean(),
                         "same_variant_bracket_dates": int(part.same_variant_bracket.sum()),
                         "finite_strike_truncation": True})
            for status, count in part[f"{variant}_status"].value_counts().items():
                rows.append({"kind": "day_status", "period": period, "variant": variant,
                             "status": status, "count": int(count)})
            if not expiries.empty:
                slices = expiries.loc[expiries.date.isin(part.date) & expiries.variant.eq(variant)]
                usable = slices.loc[slices.status.eq("ok")]
                if not usable.empty:
                    rows.append({"kind": "strike_support", "period": period, "variant": variant,
                                 "count": len(usable), "strike_count_median": usable.strike_count.median(),
                                 "log_moneyness_min_median": usable.log_moneyness_min.median(),
                                 "log_moneyness_max_median": usable.log_moneyness_max.median(),
                                 "finite_strike_truncation": True})
                for status, count in slices.status.value_counts().items():
                    rows.append({"kind": "expiry_status", "period": period, "variant": variant,
                                 "status": status, "count": int(count)})
    return daily, expiries, pd.DataFrame(rows)
