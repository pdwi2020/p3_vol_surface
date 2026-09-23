"""SVI smile calibration utilities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from p3.implied_vol import black76_vega


SVI_PARAMETER_NAMES = ("a", "b", "rho", "m", "sigma")


@dataclass(slots=True)
class SVIFitResult:
    params: dict[str, float]
    success: bool
    rmse: float
    objective: float
    iterations: int


def _coerce_params(params: dict[str, float] | Sequence[float]) -> tuple[float, float, float, float, float]:
    if isinstance(params, dict) or all(name in params for name in SVI_PARAMETER_NAMES):
        return tuple(float(params[name]) for name in SVI_PARAMETER_NAMES)
    values = tuple(float(value) for value in params)
    if len(values) != 5:
        raise ValueError("SVI params must contain exactly five values.")
    return values


def svi_total_variance(log_moneyness: float | np.ndarray, params: dict[str, float] | Sequence[float]) -> np.ndarray:
    """Evaluate raw SVI total variance."""

    a, b, rho, m, sigma = _coerce_params(params)
    k = np.asarray(log_moneyness, dtype=float)
    shifted = k - m
    return a + b * (rho * shifted + np.sqrt(shifted**2 + sigma**2))


def svi_derivatives(log_moneyness, params):
    """Analytic first and second derivatives of raw SVI with respect to k."""
    _, b, rho, m, sigma = _coerce_params(params)
    shifted = np.asarray(log_moneyness, dtype=float) - m
    root = np.sqrt(shifted**2 + sigma**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return b * (rho + shifted / root), b * sigma**2 / root**3


def black_scholes_price(
    *,
    forward: float,
    strike: float | np.ndarray,
    ttm: float,
    vol: float | np.ndarray,
    option_type: str = "call",
    discount_factor: float = 1.0,
) -> np.ndarray:
    """Black's formula on the forward."""

    strike_arr = np.asarray(strike, dtype=float)
    vol_arr = np.maximum(np.asarray(vol, dtype=float), 1e-8)
    if ttm <= 0:
        intrinsic = np.maximum(forward - strike_arr, 0.0)
        if option_type.lower().startswith("p"):
            intrinsic = np.maximum(strike_arr - forward, 0.0)
        return discount_factor * intrinsic

    sqrt_t = np.sqrt(ttm)
    d1 = (np.log(np.maximum(forward, 1e-12) / np.maximum(strike_arr, 1e-12)) + 0.5 * vol_arr**2 * ttm) / (
        vol_arr * sqrt_t
    )
    d2 = d1 - vol_arr * sqrt_t
    if option_type.lower().startswith("c"):
        return discount_factor * (forward * norm.cdf(d1) - strike_arr * norm.cdf(d2))
    return discount_factor * (strike_arr * norm.cdf(-d2) - forward * norm.cdf(-d1))


class SVICalibrator:
    """Fit raw SVI smiles on total variance."""

    def __init__(self, *, bounds: dict[str, Sequence[float]], optimizer: str = "SLSQP",
                 min_quotes_per_smile: int = 7, maxiter: int = 200,
                 weighting: str = "vega", spread_floor: float = 1e-6):
        if weighting not in {"vega", "inverse_spread"}:
            raise ValueError("weighting must be vega or inverse_spread")
        if not np.isfinite(spread_floor) or spread_floor <= 0:
            raise ValueError("spread_floor must be positive and finite")
        self.bounds = {name: tuple(bounds[name]) for name in SVI_PARAMETER_NAMES}
        self.optimizer = optimizer
        self.min_quotes_per_smile = min_quotes_per_smile
        self.maxiter = maxiter
        self.weighting = weighting
        self.spread_floor = spread_floor

    def quote_weights(self, smile_df: pd.DataFrame) -> np.ndarray:
        """Nonnegative mean-one weights for squared total-variance residuals."""
        if self.weighting == "inverse_spread":
            if not {"bid", "ask"}.issubset(smile_df.columns):
                raise ValueError("Inverse-spread weights require bid and ask prices.")
            spread = (smile_df["ask"] - smile_df["bid"]).to_numpy(dtype=float)
            if np.any(~np.isfinite(spread)) or np.any(spread < 0):
                raise ValueError("Quote spreads must be finite and nonnegative.")
            weights = 1 / np.maximum(spread, self.spread_floor)**2
        else:
            forward = smile_df["forward"].to_numpy(dtype=float)
            strikes = forward * np.exp(smile_df["log_moneyness"].to_numpy(dtype=float))
            weights = black76_vega(forward=forward, strike=strikes,
                                   ttm=smile_df["ttm"].to_numpy(dtype=float),
                                   vol=smile_df["implied_vol"].to_numpy(dtype=float),
                                   discount_factor=smile_df.get("discount_factor", 1.0))
        if np.any(~np.isfinite(weights)) or np.any(weights < 0) or not np.any(weights > 0):
            raise ValueError("Calibration weights must be finite with positive total weight.")
        weights = weights / np.max(weights)
        return weights / np.mean(weights)

    def _initial_guess(self, smile_df: pd.DataFrame) -> np.ndarray:
        k = smile_df["log_moneyness"].to_numpy(dtype=float)
        total_var = (smile_df["implied_vol"].to_numpy(dtype=float) ** 2) * float(smile_df["ttm"].iloc[0])
        median_w = float(np.median(total_var))
        width = max(np.max(k) - np.min(k), 0.1)
        curvature = float(max(np.max(total_var) - np.min(total_var), 1e-4))
        guess = np.array(
            [
                max(median_w * 0.35, self.bounds["a"][0] + 1e-4),
                np.clip(curvature / width, self.bounds["b"][0], self.bounds["b"][1]),
                -0.3,
                float(k[np.argmin(total_var)]),
                0.18,
            ],
            dtype=float,
        )
        for idx, name in enumerate(SVI_PARAMETER_NAMES):
            lower, upper = self.bounds[name]
            guess[idx] = float(np.clip(guess[idx], lower + 1e-5, upper - 1e-5))
        return guess

    def _objective(self, params: np.ndarray, k: np.ndarray,
                   target_total_var: np.ndarray, weights: np.ndarray) -> float:
        fitted = svi_total_variance(k, params)
        residual = fitted - target_total_var
        penalty = 0.0
        a, b, rho, _, sigma = params
        if a + b * sigma * np.sqrt(max(1.0 - rho**2, 1e-8)) <= 0:
            penalty += 1_000.0
        if np.any(fitted <= 0):
            penalty += 1_000.0
        return float(np.mean(weights * residual**2) + penalty)

    def fit_smile(self, smile_df: pd.DataFrame) -> SVIFitResult:
        smile_df = smile_df.copy()
        smile_df.attrs.clear()
        if smile_df["log_moneyness"].nunique() < self.min_quotes_per_smile:
            raise ValueError("Not enough unique quotes to calibrate smile.")
        k = smile_df["log_moneyness"].to_numpy(dtype=float)
        iv = smile_df["implied_vol"].to_numpy(dtype=float)
        maturities = smile_df["ttm"].to_numpy(dtype=float)
        if (np.any(~np.isfinite(k + iv + maturities)) or np.any(iv <= 0)
                or np.any(maturities <= 0) or not np.allclose(maturities, maturities[0])):
            raise ValueError("A smile requires finite quotes at one positive maturity.")
        target_total_var = iv**2 * maturities
        weights = self.quote_weights(smile_df)
        initial = self._initial_guess(smile_df)
        optimization = minimize(
            fun=self._objective,
            x0=initial,
            args=(k, target_total_var, weights),
            bounds=[self.bounds[name] for name in SVI_PARAMETER_NAMES],
            method=self.optimizer,
            options={"maxiter": self.maxiter, "ftol": 1e-14},
        )

        params = optimization.x if optimization.success else initial
        fitted = svi_total_variance(k, params)
        rmse = float(np.sqrt(np.mean((fitted - target_total_var) ** 2)))
        return SVIFitResult(
            params={name: float(value) for name, value in zip(SVI_PARAMETER_NAMES, params, strict=True)},
            success=bool(optimization.success),
            rmse=rmse,
            objective=self._objective(params, k, target_total_var, weights),
            iterations=int(getattr(optimization, "nit", 0)),
        )

    def fit(self, panel_df: pd.DataFrame) -> pd.DataFrame:
        """Fit SVI on every date/expiry smile in the panel."""

        panel_df = panel_df.copy()
        panel_df.attrs.clear()
        results: list[dict[str, float | int | str | bool | pd.Timestamp]] = []
        for (date, expiration), smile_df in panel_df.groupby(["date", "expiration"], sort=True):
            smile_df = smile_df.sort_values("log_moneyness").drop_duplicates(subset=["log_moneyness"])
            if smile_df["log_moneyness"].nunique() < self.min_quotes_per_smile:
                continue
            fit = self.fit_smile(smile_df)
            row: dict[str, float | int | str | bool | pd.Timestamp] = {
                "date": pd.Timestamp(date),
                "expiration": pd.Timestamp(expiration),
                "dte": int(smile_df["dte"].iloc[0]),
                "ttm": float(smile_df["ttm"].iloc[0]),
                "spot": float(smile_df["spot"].iloc[0]),
                "forward": float(smile_df["forward"].iloc[0]),
                "discount_factor": float(smile_df["discount_factor"].iloc[0]) if "discount_factor" in smile_df else 1.0,
                "weighting": self.weighting,
                "quote_count": int(len(smile_df)),
                "fit_success": fit.success,
                "fit_rmse": fit.rmse,
                "objective": fit.objective,
                "iterations": fit.iterations,
            }
            row.update(fit.params)
            results.append(row)

        if not results:
            raise ValueError("No smiles were calibrated. Check the option panel and calibration filters.")
        return pd.DataFrame(results).sort_values(["date", "expiration"]).reset_index(drop=True)

    def no_arb_check(self, *args, **kwargs):
        from p3.no_arb_checks import butterfly_check

        return butterfly_check(*args, **kwargs)
