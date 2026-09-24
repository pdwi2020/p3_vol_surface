"""Unstandardized PCA of consecutive-session implied-volatility changes."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles

from p3.research.alignment import require_sessions
from p3.research.surfaces import GRID_COLUMNS, K_GRID, TENORS

PERIODS = {
    "full": ("2019-01-01", "2024-12-31"),
    "2019-2021": ("2019-01-01", "2021-12-31"),
    "2022-2024": ("2022-01-01", "2024-12-31"),
    "2020_feb_apr": ("2020-02-01", "2020-04-30"),
}


def fit_grid_pca(grid: pd.DataFrame) -> dict:
    """Keep calendar gaps, center columns and orient largest loadings positive."""
    require_sessions(grid.index)
    if list(grid.columns) != GRID_COLUMNS:
        raise ValueError("PCA requires the registered IV-grid columns in order.")
    finite = grid.where(np.isfinite(grid))
    changes = finite.diff().dropna(how="any")
    result = {
        "status": "insufficient_changes",
        "session_n": len(grid),
        "complete_grid_n": int(finite.notna().all(axis=1).sum()),
        "change_n": len(changes),
        "first_change": changes.index[0].isoformat() if len(changes) else None,
        "last_change": changes.index[-1].isoformat() if len(changes) else None,
    }
    if len(changes) < 30:
        return result
    centered = changes.to_numpy() - changes.to_numpy().mean(axis=0)
    _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
    variance = singular**2
    result["rank"] = int(np.sum(singular > singular[0] * max(centered.shape) * np.finfo(float).eps))
    if not np.isfinite(variance).all() or variance.sum() <= 0:
        result["status"] = "degenerate_variance"
        return result
    loadings = vectors[:3].copy()
    for row in loadings:
        if row[np.argmax(np.abs(row))] < 0:
            row *= -1
    shares = variance[:3] / variance.sum()
    result.update(
        status="ok",
        loadings=loadings.tolist(),
        shares=shares.tolist(),
        residual_share=float(max(0, 1 - shares.sum())),
        mean_change=changes.mean().tolist(),
    )
    return result


def surface_pca_study(grid: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return loadings, variance shares and cross-period stability diagnostics."""
    require_sessions(grid.index)
    fits = {name: fit_grid_pca(grid.loc[start:end]) for name, (start, end) in PERIODS.items()}
    rows = []
    for name, result in fits.items():
        rows.append(
            {
                "scope": "sample",
                "period": name,
                **{key: value for key, value in result.items() if key not in ("loadings", "shares", "mean_change")},
            }
        )
        if result["status"] != "ok":
            continue
        for pc, (loadings, share) in enumerate(zip(result["loadings"], result["shares"], strict=True), 1):
            for index, loading in enumerate(loadings):
                rows.append(
                    {
                        "scope": "loading",
                        "period": name,
                        "component": pc,
                        "tenor_days": TENORS[index // len(K_GRID)],
                        "log_moneyness": K_GRID[index % len(K_GRID)],
                        "loading": loading,
                        "variance_share": share,
                    }
                )
    for left, right in combinations(fits, 2):
        if (
            fits[left]["status"] != "ok"
            or fits[right]["status"] != "ok"
            or min(fits[left]["rank"], fits[right]["rank"]) < 3
        ):
            rows.append({"scope": "stability", "period": left, "comparison_period": right, "status": "unavailable"})
            continue
        a, b = np.asarray(fits[left]["loadings"]), np.asarray(fits[right]["loadings"])
        for pc, angle in enumerate(subspace_angles(a.T, b.T), 1):
            rows.append(
                {
                    "scope": "principal_angle",
                    "period": left,
                    "comparison_period": right,
                    "component": pc,
                    "angle_radians": float(angle),
                    "status": "ok",
                }
            )
        for i in range(3):
            for j in range(3):
                left_loading, right_loading = a[i] - a[i].mean(), b[j] - b[j].mean()
                denominator = np.linalg.norm(left_loading) * np.linalg.norm(right_loading)
                correlation = float(abs(left_loading @ right_loading) / denominator) if denominator else np.nan
                rows.append(
                    {
                        "scope": "loading_correlation",
                        "period": left,
                        "comparison_period": right,
                        "component": i + 1,
                        "comparison_component": j + 1,
                        "absolute_correlation": correlation,
                    }
                )
    return pd.DataFrame(rows), fits
