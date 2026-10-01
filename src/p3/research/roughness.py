"""Session-preserving moment scaling and circular increment-vector bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd

from p3.research.alignment import finite_values, require_sessions

Q_VALUES = (0.5, 1., 1.5, 2., 3.)
LAGS = np.arange(1, 51)


def increment_moments(rv):
    """Joint vectors share the origin row; missing endpoints never become jumps."""
    require_sessions(rv.index)
    values = finite_values(rv, nonnegative=True).where(rv > 0)
    log_sigma = .5 * np.log(values)
    differences = np.column_stack([(log_sigma.shift(-int(lag)) - log_sigma).abs() for lag in LAGS])
    return differences[:, :, None] ** np.asarray(Q_VALUES)[None, None, :]


def _scaling_fit(moments, counts, minimum=100):
    valid = np.isfinite(moments) & (moments > 0) & (counts >= minimum)
    design = np.column_stack([np.ones(len(LAGS)), np.log(LAGS)])
    coefficients = np.full((2, len(Q_VALUES)), np.nan)
    r_squared = np.full(len(Q_VALUES), np.nan)
    for j in range(len(Q_VALUES)):
        if valid[:, j].all():
            response = np.log(moments[:, j])
            beta = np.linalg.lstsq(design, response, rcond=None)[0]
            coefficients[:, j] = beta
            residual = response - design @ beta
            total = np.sum((response - response.mean())**2)
            r_squared[j] = 1 - (residual @ residual) / total if total > 0 else np.nan
    return coefficients, r_squared


def _means(vectors):
    valid = np.isfinite(vectors)
    counts = valid.sum(axis=0)
    sums = np.where(valid, vectors, 0.).sum(axis=0)
    return np.divide(sums, counts, out=np.full(sums.shape, np.nan), where=counts > 0), counts


def roughness_study(rv, *, reps=1000, block_length=100, seed=1729, progress=None):
    """Percentile intervals resample aligned moment vectors, never price levels."""
    if reps < 1 or block_length < 1:
        raise ValueError("Positive bootstrap replication and block counts are required.")
    vectors = increment_moments(rv)
    n = len(vectors)
    if not n:
        raise ValueError("A nonempty session panel is required.")
    moments, counts = _means(vectors)
    beta, r_squared = _scaling_fit(moments, counts)
    estimates = beta[1] / np.asarray(Q_VALUES)
    rng = np.random.default_rng(seed)
    bootstrap = np.full((reps, len(Q_VALUES)), np.nan)
    for repetition in range(reps):
        starts = rng.integers(0, n, size=int(np.ceil(n / block_length)))
        indices = ((starts[:, None] + np.arange(block_length)) % n).ravel()[:n]
        boot_moments, boot_counts = _means(vectors[indices])
        boot_beta, _ = _scaling_fit(boot_moments, boot_counts)
        bootstrap[repetition] = boot_beta[1] / np.asarray(Q_VALUES)
        if progress is not None and ((repetition + 1) % 100 == 0 or repetition + 1 == reps):
            progress({"stage": "roughness_bootstrap", "completed": repetition + 1, "total": reps})
    rows = []
    # A shortened offline benchmark uses the same 90% successful-replication rule.
    required = int(np.ceil(.9 * reps))
    for j, q in enumerate(Q_VALUES):
        successful = bootstrap[np.isfinite(bootstrap[:, j]), j]
        valid_fit = np.isfinite(estimates[j])
        valid_interval = valid_fit and len(successful) >= required
        lower, upper = np.quantile(successful, [.025, .975]) if valid_interval else (np.nan, np.nan)
        rows.append({"kind": "roughness_estimate", "q": q, "h": estimates[j], "intercept": beta[0, j],
                     "slope": beta[1, j], "r_squared": r_squared[j], "lags": len(LAGS),
                     "pairs_min": int(counts[:, j].min()), "pairs_max": int(counts[:, j].max()),
                     "sessions": n, "ci_lower": lower, "ci_upper": upper,
                     "bootstrap_reps": reps, "bootstrap_valid": len(successful),
                     "bootstrap_failures": reps - len(successful), "block_length": block_length,
                     "seed": seed, "status": "ok" if valid_interval else (
                         "insufficient_bootstrap" if valid_fit else "unavailable_moments")})
        for i, lag in enumerate(LAGS):
            rows.append({"kind": "increment_moment", "q": q, "lag": int(lag), "moment": moments[i, j],
                         "pairs": int(counts[i, j]),
                         "status": "ok" if counts[i, j] >= 100 and moments[i, j] > 0 else "unavailable"})
    return pd.DataFrame(rows), pd.DataFrame(bootstrap, columns=[f"h_q{q:g}" for q in Q_VALUES])
