"""Registered daily SVI/SSVI fits, diagnostics and implied-volatility grids."""

from __future__ import annotations

import numpy as np
import pandas as pd

from p3.no_arb_checks import butterfly_check, calendar_check
from p3.ssvi import fit_ssvi_surface, phi_theta, ssvi_to_raw_svi_slice, ssvi_total_variance
from p3.svi_calibration import SVICalibrator, svi_total_variance

BOUNDS = {"a": (0.0001, 0.25), "b": (0.001, 2.0), "rho": (-0.999, 0.999), "m": (-1.0, 1.0), "sigma": (0.01, 1.0)}
K_GRID = np.round(np.arange(-0.30, 0.201, 0.05), 2)
TENORS = (30, 60, 90, 180, 365)
CHECK_GRID = np.linspace(-2.0, 2.0, 801)
DTE_BUCKETS = ("7-30", "31-90", "91-180", "181-365", "366-730")
GRID_COLUMNS = [f"iv_{tenor:03d}_{k:+.2f}" for tenor in TENORS for k in K_GRID]


def dte_bucket(dte: int) -> str:
    if not 7 <= dte <= 730:
        raise ValueError("Surface maturities must lie in the registered 7-730 day window.")
    return DTE_BUCKETS[int(np.searchsorted([30, 90, 180, 365], dte, side="left"))]


def _fit_diagnostics(smile: pd.DataFrame, params: dict) -> dict:
    ttm = float(smile.ttm.iloc[0])
    values = svi_total_variance(smile.log_moneyness.to_numpy(), params)
    checks = butterfly_check(params, forward=float(smile.forward.iloc[0]), ttm=ttm, k_grid=CHECK_GRID)
    positive = bool(np.isfinite(values).all() and (values > 0).all() and checks["parameters_valid"])
    error = (100.0 * (np.sqrt(values / ttm) - smile.implied_vol.to_numpy())) if positive else None
    return {
        **checks,
        "positive_fit": positive,
        "iv_sse": float(error @ error) if error is not None else np.nan,
        "iv_rmse_vol_points": float(np.sqrt(np.mean(error**2))) if error is not None else np.nan,
    }


def surface_grid(params, support: pd.DataFrame) -> dict:
    """Evaluate IV inside maturity support and flag strike extrapolation.

    At an interpolated tenor a grid strike is flagged unless it lies inside
    the observed support of both bracketing maturities. No tail is filled
    or clipped by this diagnostic flag.
    """
    result = {"status": "maturity_not_bracketed", "values": None, "extrapolated_fraction": None}
    target = np.asarray(TENORS) / 365.0
    maturities = np.asarray(sorted(params.theta_t))
    if target.min() < maturities.min() or target.max() > maturities.max():
        return result
    support = support.set_index("ttm").reindex(maturities)
    if not np.isfinite(support[["k_min", "k_max"]].to_numpy()).all():
        raise ValueError("Quote support must cover every fitted maturity.")
    values, extrapolated = [], []
    for ttm in target:
        upper = int(np.searchsorted(maturities, ttm))
        lower = upper if maturities[upper] == ttm else upper - 1
        k_min = float(support.k_min.iloc[lower : upper + 1].max())
        k_max = float(support.k_max.iloc[lower : upper + 1].min())
        variance = ssvi_total_variance(K_GRID, ttm, params)
        if not np.isfinite(variance).all() or (variance <= 0).any():
            result["status"] = "nonpositive_grid"
            return result
        values.extend(np.sqrt(variance / ttm).tolist())
        extrapolated.extend(((K_GRID < k_min) | (K_GRID > k_max)).tolist())
    return {"status": "ok", "values": values, "extrapolated_fraction": float(np.mean(extrapolated))}


def _calendar(rows: list[dict]) -> dict:
    valid = [row for row in rows if row["status"] == "ok"]
    if len(valid) < 2:
        return {
            "status": "insufficient_slices",
            "slices": len(valid),
            "checked_pairs": 0,
            "calendar_violation_count": 0,
            "theta_violation_count": 0,
            "theta_checked_pairs": 0,
        }
    return {
        "status": "ok",
        "slices": len(valid),
        "theta_checked_pairs": len(valid) - 1,
        **calendar_check(pd.DataFrame(valid), k_grid=CHECK_GRID),
    }


def fit_surface_day(panel: pd.DataFrame, date: pd.Timestamp) -> dict:
    """Calibrate accepted price-derived quotes; unsuccessful fits stay labelled."""
    date = pd.Timestamp(date)
    report = {
        "date": date.date().isoformat(),
        "quote_count": len(panel),
        "svi": [],
        "ssvi": [],
        "surface_status": "no_filtered_quotes",
        "grid": {"status": "unavailable", "values": None, "extrapolated_fraction": None},
        "ssvi_params": None,
    }
    if panel.empty:
        report["calendar"] = {model: _calendar([]) for model in ("svi", "ssvi")}
        return report
    required = {
        "date",
        "expiration",
        "strike",
        "dte",
        "ttm",
        "forward",
        "discount_factor",
        "spot",
        "log_moneyness",
        "implied_vol",
    }
    if not required.issubset(panel):
        raise ValueError("Surface panel is missing required price-derived quote fields.")
    if not pd.to_datetime(panel.date).eq(date).all() or panel.duplicated(["expiration", "strike"]).any():
        raise ValueError("A daily OTM panel needs one date and distinct strikes per expiry.")
    if not panel.dte.between(7, 730).all():
        raise ValueError("Quotes are outside registered maturity bounds.")
    numeric = panel[["strike", "ttm", "forward", "discount_factor", "implied_vol"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric <= 0).any():
        raise ValueError("Fitting inputs must be positive and finite.")
    if not np.allclose(panel.ttm * 365, panel.dte, atol=1e-10, rtol=0):
        raise ValueError("Maturities must follow ACT/365.")
    if not ((pd.to_datetime(panel.expiration) - date).dt.days == panel.dte).all():
        raise ValueError("Expiry dates must match the recorded DTE.")
    calibrator = SVICalibrator(bounds=BOUNDS, min_quotes_per_smile=7, maxiter=200, weighting="vega")
    accepted = []
    seed = {}
    support = []
    for expiration, smile in panel.groupby("expiration", sort=True):
        smile = smile.sort_values("log_moneyness")
        ttm, dte = float(smile.ttm.iloc[0]), int(smile.dte.iloc[0])
        row = {
            "date": report["date"],
            "expiration": pd.Timestamp(expiration).date().isoformat(),
            "ttm": ttm,
            "dte": dte,
            "dte_bucket": dte_bucket(dte),
            "quote_count": len(smile),
            "forward": float(smile.forward.iloc[0]),
            "discount_factor": float(smile.discount_factor.iloc[0]),
            "k_min": float(smile.log_moneyness.min()),
            "k_max": float(smile.log_moneyness.max()),
            "status": "insufficient_quotes",
        }
        if len(smile) >= 7:
            try:
                fitted = calibrator.fit_smile(smile)
                row.update(fit_success=fitted.success, iterations=fitted.iterations, objective=fitted.objective)
                if fitted.success:
                    row.update(fitted.params)
                    row.update(_fit_diagnostics(smile, fitted.params))
                    row["status"] = "ok" if row["positive_fit"] else "nonpositive_fit"
                else:
                    row["status"] = "fit_failed"
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
                row.update(status="fit_error", error=type(error).__name__)
        report["svi"].append(row)
        if row["status"] == "ok":
            accepted.append(smile)
            seed[ttm] = float(svi_total_variance(0.0, row))
            support.append({"ttm": ttm, "k_min": row["k_min"], "k_max": row["k_max"]})
    report["surface_status"] = "insufficient_converged_expiries"
    if len(accepted) >= 5:
        eligible = pd.concat(accepted, ignore_index=True)
        try:
            fitted = fit_ssvi_surface(
                eligible,
                bounds=BOUNDS,
                min_quotes_per_smile=7,
                maxiter=200,
                weighting="vega",
                seed_theta_t=seed,
                init_params={"rho": -0.4, "eta": 0.8, "gamma": 0.25},
            )
            report.update(
                surface_status="ok" if fitted.success else "fit_failed",
                ssvi_fit_success=fitted.success,
                ssvi_iterations=fitted.iterations,
                ssvi_objective=fitted.objective,
            )
            if fitted.success:
                for smile in accepted:
                    ttm = float(smile.ttm.iloc[0])
                    params = ssvi_to_raw_svi_slice(ttm, fitted.params)
                    row = next(row for row in report["svi"] if row["ttm"] == ttm).copy()
                    for name in ("iterations", "objective", "fit_success"):
                        row.pop(name, None)
                    row.update(params)
                    row.update(_fit_diagnostics(smile, params))
                    row["theta"] = fitted.params.theta_t[ttm]
                    row["phi"] = float(phi_theta(row["theta"], fitted.params))
                    row["status"] = "ok" if row["positive_fit"] else "nonpositive_fit"
                    report["ssvi"].append(row)
                if all(row["status"] == "ok" for row in report["ssvi"]):
                    report["ssvi_params"] = fitted.params.model_dump(mode="json")
                    report["grid"] = surface_grid(fitted.params, pd.DataFrame(support))
                else:
                    report["surface_status"] = "nonpositive_fit"
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
            report.update(surface_status="fit_error", error=type(error).__name__)
            report["ssvi_params"] = None
            report["grid"] = {"status": "unavailable", "values": None, "extrapolated_fraction": None}
    represented = {row["expiration"] for row in report["ssvi"]}
    for raw in report["svi"]:
        if raw["expiration"] not in represented:
            report["ssvi"].append(
                {name: raw[name] for name in ("date", "expiration", "ttm", "dte", "dte_bucket", "quote_count")}
            )
            report["ssvi"][-1]["status"] = (
                "excluded_slice" if report["surface_status"] == "ok" else report["surface_status"]
            )
    report["calendar"] = {model: _calendar(report[model]) for model in ("svi", "ssvi")}
    return report


def summarize_surfaces(reports: list[dict]) -> pd.DataFrame:
    """Pooled IV errors and explicit slice, point and calendar denominators."""
    rows = []
    periods = {"all": reports}
    for year in sorted({pd.Timestamp(report["date"]).year for report in reports}):
        periods[str(year)] = [r for r in reports if pd.Timestamp(r["date"]).year == year]
    for period, daily in periods.items():
        for model in ("svi", "ssvi"):
            for bucket in DTE_BUCKETS:
                slices = [row for report in daily for row in report[model] if row["dte_bucket"] == bucket]
                accepted = [row for row in slices if row["status"] == "ok"]
                quotes = sum(row["quote_count"] for row in accepted)
                rows.append(
                    {
                        "period": period,
                        "model": model,
                        "scope": "slice",
                        "dte_bucket": bucket,
                        "dates": len(daily),
                        "slices": len(slices),
                        "accepted_slices": len(accepted),
                        "failed_slices": sum(
                            row["status"] in ("fit_failed", "fit_error", "nonpositive_fit") for row in slices
                        ),
                        "unavailable_slices": sum(
                            row["status"]
                            not in ("ok", "fit_failed", "fit_error", "nonpositive_fit", "insufficient_quotes")
                            for row in slices
                        ),
                        "insufficient_slices": sum(row["status"] == "insufficient_quotes" for row in slices),
                        "quotes_scored": quotes,
                        "iv_rmse_vol_points": np.sqrt(sum(row["iv_sse"] for row in accepted) / quotes)
                        if quotes
                        else np.nan,
                        "butterfly_failed_slices": sum(not row["butterfly_pass"] for row in accepted),
                        "butterfly_violation_count": sum(row["butterfly_violation_count"] for row in accepted),
                        "checked_points": sum(row["checked_points"] for row in accepted),
                        "wing_failed_slices": sum(not row["wing_slope_pass"] for row in accepted),
                    }
                )
            calendars = [r["calendar"][model] for r in daily if r["calendar"][model]["status"] == "ok"]
            rows.append(
                {
                    "period": period,
                    "model": model,
                    "scope": "calendar",
                    "dates": len(daily),
                    "dates_checked": len(calendars),
                    "checked_pairs": sum(r["checked_pairs"] for r in calendars),
                    "calendar_violation_count": sum(r["calendar_violation_count"] for r in calendars),
                    "theta_checked_pairs": sum(r["theta_checked_pairs"] for r in calendars),
                    "theta_violation_count": sum(r["theta_violation_count"] for r in calendars),
                }
            )
        grid_reports = [r["grid"] for r in daily if r["grid"]["status"] == "ok"]
        rows.append(
            {
                "period": period,
                "model": "ssvi",
                "scope": "grid",
                "dates": len(daily),
                "complete_grids": len(grid_reports),
                "grid_points_per_date": len(GRID_COLUMNS),
                "strike_extrapolated_fraction_mean": np.mean([r["extrapolated_fraction"] for r in grid_reports])
                if grid_reports
                else np.nan,
            }
        )
        for status in sorted({r["surface_status"] for r in daily}):
            rows.append(
                {
                    "period": period,
                    "model": "ssvi",
                    "scope": "surface_status",
                    "status": status,
                    "dates": sum(r["surface_status"] == status for r in daily),
                }
            )
    return pd.DataFrame(rows)
