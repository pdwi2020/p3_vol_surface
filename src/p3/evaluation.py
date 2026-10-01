"""Numerical arbitrage-check aggregation for local calibration diagnostics."""

from __future__ import annotations

import pandas as pd


def no_arb_pass_rates(smile_checks: pd.DataFrame, calendar_checks: pd.DataFrame) -> dict[str, float | int]:
    butterfly_rate = float(smile_checks["butterfly_pass"].mean()) if not smile_checks.empty else 0.0
    calendar_rate = float(calendar_checks["calendar_pass"].mean()) if not calendar_checks.empty else 0.0
    return {
        "butterfly_pass_rate": butterfly_rate,
        "calendar_pass_rate": calendar_rate,
        "overall_no_arb_rate": float(min(butterfly_rate, calendar_rate)),
        "butterfly_failed_smiles": int((~smile_checks["butterfly_pass"]).sum()) if not smile_checks.empty else 0,
        "calendar_failed_dates": int((~calendar_checks["calendar_pass"]).sum()) if not calendar_checks.empty else 0,
        "butterfly_violation_count": int(smile_checks.get("butterfly_violation_count", pd.Series(dtype=int)).sum()),
        "calendar_violation_count": int(calendar_checks.get("calendar_violation_count", pd.Series(dtype=int)).sum()),
        "theta_violation_count": int(calendar_checks.get("theta_violation_count", pd.Series(dtype=int)).sum()),
    }
