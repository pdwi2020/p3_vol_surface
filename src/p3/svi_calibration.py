"""SVI smile calibration utilities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm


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

    def __init__(self, *, bounds: dict[str, Sequence[float]], optimizer: str = "SLSQP", min_quotes_per_smile: int = 7, maxiter: int = 200):
        self.bounds = {name: tuple(bounds[name]) for name in SVI_PARAMETER_NAMES}
        self.optimizer = optimizer
        self.min_quotes_per_smile = min_quotes_per_smile
        self.maxiter = maxiter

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

    def _objective(self, params: np.ndarray, smile_df: pd.DataFrame) -> float:
        k = smile_df["log_moneyness"].to_numpy(dtype=float)
        target_total_var = (smile_df["implied_vol"].to_numpy(dtype=float) ** 2) * float(smile_df["ttm"].iloc[0])
        fitted = svi_total_variance(k, params)
        residual = fitted - target_total_var
        penalty = 0.0
        a, b, rho, _, sigma = params
        if a + b * sigma * np.sqrt(max(1.0 - rho**2, 1e-8)) <= 0:
            penalty += 1_000.0
        if np.any(fitted <= 0):
            penalty += 1_000.0
        return float(np.mean(residual**2) + penalty)

    def fit_smile(self, smile_df: pd.DataFrame) -> SVIFitResult:
        smile_df = smile_df.copy()
        smile_df.attrs.clear()
        if smile_df["log_moneyness"].nunique() < self.min_quotes_per_smile:
            raise ValueError("Not enough unique quotes to calibrate smile.")

        initial = self._initial_guess(smile_df)
        optimization = minimize(
            fun=self._objective,
            x0=initial,
            args=(smile_df,),
            bounds=[self.bounds[name] for name in SVI_PARAMETER_NAMES],
            method=self.optimizer,
            options={"maxiter": self.maxiter, "ftol": 1e-10},
        )

        params = optimization.x if optimization.success else initial
        target_total_var = (smile_df["implied_vol"].to_numpy(dtype=float) ** 2) * float(smile_df["ttm"].iloc[0])
        fitted = svi_total_variance(smile_df["log_moneyness"].to_numpy(dtype=float), params)
        rmse = float(np.sqrt(np.mean((fitted - target_total_var) ** 2)))
        return SVIFitResult(
            params={name: float(value) for name, value in zip(SVI_PARAMETER_NAMES, params, strict=True)},
            success=bool(optimization.success),
            rmse=rmse,
            objective=float(optimization.fun),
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
