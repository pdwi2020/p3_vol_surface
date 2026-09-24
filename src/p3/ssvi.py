"""SSVI surface calibration utilities.

Implements the Surface SVI (SSVI) parameterization introduced by Gatheral and
Jacquier (2014): Definition 4.1 / Equation (4.1) for the surface itself,
Theorem 4.1 for calendar-spread arbitrage, Theorem 4.2 for butterfly-arbitrage
penalties, and Lemma 4.1 for the exact SSVI-to-raw-SVI slice conversion.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.interpolate import PchipInterpolator
from scipy.optimize import OptimizeResult, minimize
from sklearn.isotonic import IsotonicRegression

from p3.svi_calibration import SVICalibrator, svi_total_variance

PhiForm = Literal["power_law", "heston_like"]
RawSVIParams: TypeAlias = dict[str, float]

_RHO_LIMIT = 0.999
_MIN_POSITIVE = 1e-10
_POWER_LAW_BOUNDS = {"eta": (1e-6, 50.0), "gamma": (1e-6, 0.499)}
_HESTON_LIKE_BOUNDS = {"lambda": (1e-6, 250.0)}


@dataclass(slots=True)
class SSVIFitResult:
    params: "SSVIParams"
    success: bool
    rmse: float
    objective: float
    iterations: int


class SSVIParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    theta_t: dict[float, float] = Field(description="ATM total variance term structure keyed by maturity in years.")
    rho: float = Field(description="SSVI correlation parameter.")
    phi_form: PhiForm = Field(default="power_law")
    phi_params: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_surface(self) -> "SSVIParams":
        if not self.theta_t:
            raise ValueError("theta_t must contain at least one maturity.")
        ordered = {float(ttm): float(theta) for ttm, theta in sorted(self.theta_t.items())}
        if any(ttm <= 0 for ttm in ordered):
            raise ValueError("theta_t maturities must be strictly positive.")
        if any(theta <= 0 for theta in ordered.values()):
            raise ValueError("theta_t values must be strictly positive.")
        self.theta_t = ordered
        self.rho = float(np.clip(self.rho, -_RHO_LIMIT, _RHO_LIMIT))
        self.phi_params = {str(name): float(value) for name, value in self.phi_params.items()}

        if self.phi_form == "power_law":
            eta = float(self.phi_params.get("eta", np.nan))
            gamma = float(self.phi_params.get("gamma", np.nan))
            if not np.isfinite(eta) or eta <= 0:
                raise ValueError("power_law phi requires eta > 0.")
            if not np.isfinite(gamma) or not (0.0 < gamma < 0.5):
                raise ValueError("power_law phi requires gamma in (0, 0.5).")
        else:
            lambda_ = float(self.phi_params.get("lambda", np.nan))
            if not np.isfinite(lambda_) or lambda_ <= 0:
                raise ValueError("heston_like phi requires lambda > 0.")
        return self


def _theta_curve(params: SSVIParams) -> tuple[np.ndarray, np.ndarray]:
    maturities = np.asarray(list(params.theta_t.keys()), dtype=float)
    theta_values = np.asarray(list(params.theta_t.values()), dtype=float)
    return maturities, theta_values


def _evaluate_theta(ttm: float | np.ndarray, params: SSVIParams) -> np.ndarray:
    maturity_grid, theta_grid = _theta_curve(params)
    requested = np.asarray(ttm, dtype=float)
    if requested.ndim == 0:
        requested = requested.reshape(1)
    clipped = np.clip(requested, maturity_grid[0], maturity_grid[-1])
    if len(maturity_grid) == 1:
        evaluated = np.full_like(clipped, theta_grid[0], dtype=float)
    else:
        interpolator = PchipInterpolator(maturity_grid, theta_grid, extrapolate=False)
        evaluated = np.asarray(interpolator(clipped), dtype=float)
    return np.maximum(evaluated, _MIN_POSITIVE)


def _phi_from_form(theta: np.ndarray, phi_form: PhiForm, phi_params: Mapping[str, float]) -> np.ndarray:
    theta_safe = np.maximum(np.asarray(theta, dtype=float), _MIN_POSITIVE)
    if phi_form == "power_law":
        eta = float(phi_params["eta"])
        gamma = float(phi_params["gamma"])
        return eta * np.power(theta_safe, -gamma)

    lambda_ = float(phi_params["lambda"])
    scaled = lambda_ * theta_safe
    phi = np.empty_like(scaled)
    small = np.abs(scaled) < 1e-6
    if np.any(small):
        x = scaled[small]
        phi[small] = 0.5 - x / 6.0 + (x**2) / 24.0
    if np.any(~small):
        x = scaled[~small]
        phi[~small] = (x + np.expm1(-x)) / np.square(x)
    return phi


def phi_theta(theta: float | np.ndarray, params: SSVIParams) -> np.ndarray:
    """Evaluate the SSVI phi(theta) function for the configured parametric form."""

    return _phi_from_form(theta, params.phi_form, params.phi_params)


def ssvi_total_variance(log_moneyness: float | np.ndarray, ttm: float | np.ndarray, params: SSVIParams) -> np.ndarray:
    """Evaluate the SSVI total variance surface from Gatheral-Jacquier (2014, Eq. 4.1)."""

    k, expiry = np.broadcast_arrays(np.asarray(log_moneyness, dtype=float), np.asarray(ttm, dtype=float))
    theta = _evaluate_theta(expiry, params)
    rho = float(np.clip(params.rho, -_RHO_LIMIT, _RHO_LIMIT))
    phi = phi_theta(theta, params)
    affine = phi * k + rho
    sqrt_term = np.sqrt(np.square(affine) + max(1.0 - rho**2, 1e-12))
    return 0.5 * theta * (1.0 + rho * phi * k + sqrt_term)


def _project_theta_term_structure(theta_by_ttm: Mapping[float, float]) -> dict[float, float]:
    maturities = np.asarray(sorted(theta_by_ttm), dtype=float)
    theta_values = np.asarray([theta_by_ttm[ttm] for ttm in maturities], dtype=float)
    if np.all(theta_values <= _MIN_POSITIVE):
        raise ValueError("Degenerate theta_t term structure: ATM total variance is numerically zero across expiries.")
    if np.ptp(theta_values) <= 1e-8:
        raise ValueError("Degenerate theta_t term structure: ATM total variance is flat across expiries.")

    if np.all(np.diff(theta_values) >= -1e-12):
        projected = theta_values
    else:
        projector = IsotonicRegression(increasing=True, out_of_bounds="clip")
        projected = np.asarray(projector.fit_transform(maturities, theta_values), dtype=float)
    return {float(ttm): float(max(theta, _MIN_POSITIVE)) for ttm, theta in zip(maturities, projected, strict=True)}


def _surface_theta_seed(
    panel: pd.DataFrame,
    *,
    bounds: Mapping[str, Sequence[float]],
    optimizer: str,
    min_quotes_per_smile: int,
    maxiter: int,
    weighting: str = "vega",
    spread_floor: float = 1e-6,
) -> tuple[dict[float, float], pd.DataFrame]:
    calibrator = SVICalibrator(
        bounds=bounds,
        optimizer=optimizer,
        min_quotes_per_smile=min_quotes_per_smile,
        maxiter=maxiter,
        weighting=weighting,
        spread_floor=spread_floor,
    )
    rows: list[dict[str, float | bool | pd.Timestamp]] = []
    for expiration, smile_df in panel.groupby("expiration", sort=True):
        smile = smile_df.sort_values("log_moneyness").drop_duplicates(subset=["log_moneyness"])
        if smile["log_moneyness"].nunique() < min_quotes_per_smile:
            continue
        fit = calibrator.fit_smile(smile)
        theta = float(svi_total_variance(0.0, fit.params))
        rows.append(
            {
                "expiration": pd.Timestamp(expiration),
                "ttm": float(smile["ttm"].iloc[0]),
                "dte": int(smile["dte"].iloc[0]),
                "theta": theta,
                "rho": float(fit.params["rho"]),
                "b": float(fit.params["b"]),
                "fit_success": fit.success,
            }
        )
    if len(rows) < 3:
        raise ValueError("SSVI calibration requires at least three expirations with enough quotes for a single-date surface.")
    theta_seed = {float(row["ttm"]): float(row["theta"]) for row in rows}
    return theta_seed, pd.DataFrame(rows).sort_values("ttm").reset_index(drop=True)


def _estimate_initial_vector(
    theta_t: Mapping[float, float],
    slice_seed: pd.DataFrame,
    *,
    phi_form: PhiForm,
    init_params: Mapping[str, float],
) -> np.ndarray:
    rho0 = float(np.clip(np.median(slice_seed["rho"].to_numpy(dtype=float)), -_RHO_LIMIT, _RHO_LIMIT))
    if not np.isfinite(rho0):
        rho0 = float(init_params.get("rho", -0.4))

    theta_values = np.asarray(list(theta_t.values()), dtype=float)
    phi_proxy = np.maximum(2.0 * slice_seed["b"].to_numpy(dtype=float) / np.maximum(theta_values, _MIN_POSITIVE), 1e-6)

    if phi_form == "power_law":
        eta0 = float(init_params.get("eta", 0.8))
        gamma0 = float(init_params.get("gamma", 0.25))
        if len(theta_values) >= 2 and np.all(theta_values > 0) and np.all(phi_proxy > 0):
            coefficients = np.polyfit(np.log(theta_values), np.log(phi_proxy), deg=1)
            gamma0 = float(np.clip(-coefficients[0], _POWER_LAW_BOUNDS["gamma"][0], _POWER_LAW_BOUNDS["gamma"][1]))
            eta0 = float(np.clip(np.exp(coefficients[1]), _POWER_LAW_BOUNDS["eta"][0], _POWER_LAW_BOUNDS["eta"][1]))
        return np.asarray([rho0, eta0, gamma0], dtype=float)

    lambda0 = float(init_params.get("lambda", 1.0))
    return np.asarray([rho0, lambda0], dtype=float)


def _vector_to_phi_params(vector: np.ndarray, phi_form: PhiForm) -> tuple[float, dict[str, float]]:
    rho = float(np.clip(vector[0], -_RHO_LIMIT, _RHO_LIMIT))
    if phi_form == "power_law":
        return rho, {"eta": float(vector[1]), "gamma": float(vector[2])}
    return rho, {"lambda": float(vector[1])}


def _parameter_bounds(phi_form: PhiForm) -> list[tuple[float, float]]:
    bounds = [(-_RHO_LIMIT, _RHO_LIMIT)]
    if phi_form == "power_law":
        bounds.extend([_POWER_LAW_BOUNDS["eta"], _POWER_LAW_BOUNDS["gamma"]])
    else:
        bounds.append(_HESTON_LIKE_BOUNDS["lambda"])
    return bounds


def _butterfly_penalty(theta_t: Mapping[float, float], rho: float, phi_form: PhiForm, phi_params: Mapping[str, float]) -> float:
    theta_values = np.asarray(list(theta_t.values()), dtype=float)
    theta_grid = np.linspace(float(theta_values.min()), float(theta_values.max()), max(12, len(theta_values)))
    phi_values = _phi_from_form(theta_grid, phi_form, phi_params)
    scale = 1.0 + abs(rho)
    lhs1 = theta_grid * phi_values * scale
    lhs2 = theta_grid * np.square(phi_values) * scale
    penalty1 = np.square(np.clip(lhs1 - 3.999, 0.0, None)).sum()
    penalty2 = np.square(np.clip(lhs2 - 4.0, 0.0, None)).sum()
    return 100.0 * float(penalty1 + penalty2)


def _objective(
    vector: np.ndarray,
    *,
    phi_form: PhiForm,
    theta_t: Mapping[float, float],
    log_moneyness: np.ndarray,
    maturities: np.ndarray,
    target_total_variance: np.ndarray,
    weights: np.ndarray,
) -> float:
    rho, phi_params = _vector_to_phi_params(vector, phi_form)
    params = SSVIParams(theta_t=dict(theta_t), rho=rho, phi_form=phi_form, phi_params=phi_params)
    fitted = ssvi_total_variance(log_moneyness, maturities, params)
    residual = fitted - target_total_variance
    penalty = 0.0
    if np.any(~np.isfinite(fitted)) or np.any(fitted <= 0):
        penalty += 1_000.0
    penalty += _butterfly_penalty(theta_t, rho, phi_form, phi_params)
    return float(np.mean(weights * np.square(residual)) + penalty)


def _validate_surface_panel(panel: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"date", "expiration", "dte", "ttm", "spot", "forward", "log_moneyness", "implied_vol"}
    missing = sorted(required_columns - set(panel.columns))
    if missing:
        raise ValueError(f"SSVI calibration panel is missing required columns: {', '.join(missing)}")
    surface = panel.copy()
    surface.attrs.clear()
    surface["date"] = pd.to_datetime(surface["date"]).dt.tz_localize(None).dt.normalize()
    surface["expiration"] = pd.to_datetime(surface["expiration"]).dt.tz_localize(None).dt.normalize()
    if surface["date"].nunique() != 1:
        raise ValueError("SSVI calibration expects a single-date panel; group the option panel by date first.")
    if surface["expiration"].nunique() < 3:
        raise ValueError("SSVI calibration requires at least three expirations for a single-date surface.")
    return surface.sort_values(["ttm", "log_moneyness", "option_type" if "option_type" in surface.columns else "expiration"]).reset_index(drop=True)


def fit_ssvi_surface(
    panel: pd.DataFrame,
    phi_form: PhiForm = "power_law",
    *,
    init_params: Mapping[str, float] | None = None,
    bounds: Mapping[str, Sequence[float]] | None = None,
    optimizer: str = "SLSQP",
    min_quotes_per_smile: int = 7,
    maxiter: int = 400,
    weighting: str = "vega",
    spread_floor: float = 1e-6,
    seed_theta_t: Mapping[float, float] | None = None,
) -> SSVIFitResult:
    """Calibrate SSVI; a supplied ATM seed uses explicit initial parameters.

    Supplied seeds avoid repeating slice fits. Callers must derive them
    from accepted calibrations at exactly the panel's maturities. They are
    projected monotonically just like the internally calibrated seed.
    """

    surface = _validate_surface_panel(panel)
    init_guess = dict(init_params or {})
    inner_bounds = bounds or {
        "a": (0.0001, 0.25),
        "b": (0.001, 2.0),
        "rho": (-0.999, 0.999),
        "m": (-1.0, 1.0),
        "sigma": (0.01, 1.0),
    }

    if seed_theta_t is None:
        theta_seed_raw, slice_seed = _surface_theta_seed(
            surface, bounds=inner_bounds, optimizer=optimizer,
            min_quotes_per_smile=min_quotes_per_smile, maxiter=maxiter,
            weighting=weighting, spread_floor=spread_floor,
        )
    else:
        theta_seed_raw = {float(ttm): float(theta) for ttm, theta in seed_theta_t.items()}
        if (set(theta_seed_raw) != set(surface["ttm"].unique())
                or not np.isfinite(list(theta_seed_raw.values())).all()
                or any(theta <= 0 for theta in theta_seed_raw.values())):
            raise ValueError("Supplied ATM seeds must be positive, finite and match panel maturities.")
    theta_seed = _project_theta_term_structure(theta_seed_raw)

    target_total_variance = np.square(surface["implied_vol"].to_numpy(dtype=float)) * surface["ttm"].to_numpy(dtype=float)
    log_moneyness = surface["log_moneyness"].to_numpy(dtype=float)
    maturities = surface["ttm"].to_numpy(dtype=float)
    weights = SVICalibrator(bounds=inner_bounds, weighting=weighting,
                            spread_floor=spread_floor).quote_weights(surface)

    if seed_theta_t is None:
        initial_vector = _estimate_initial_vector(theta_seed, slice_seed, phi_form=phi_form, init_params=init_guess)
    else:
        names = ("rho", "eta", "gamma") if phi_form == "power_law" else ("rho", "lambda")
        defaults = {"rho": -0.4, "eta": 0.8, "gamma": 0.25, "lambda": 1.0}
        initial_vector = np.asarray([init_guess.get(name, defaults[name]) for name in names], dtype=float)
        if any(not np.isfinite(value) or not lower <= value <= upper for value, (lower, upper)
               in zip(initial_vector, _parameter_bounds(phi_form), strict=True)):
            raise ValueError("Initial SSVI parameters must be finite and within bounds.")
    optimization: OptimizeResult = minimize(
        fun=lambda vector: _objective(
            vector,
            phi_form=phi_form,
            theta_t=theta_seed,
            log_moneyness=log_moneyness,
            maturities=maturities,
            target_total_variance=target_total_variance,
            weights=weights,
        ),
        x0=initial_vector,
        method=optimizer,
        bounds=_parameter_bounds(phi_form),
        options={"maxiter": maxiter, "ftol": 1e-10},
    )

    fitted_vector = optimization.x if np.all(np.isfinite(optimization.x)) else initial_vector
    rho, phi_params = _vector_to_phi_params(fitted_vector, phi_form)
    params = SSVIParams(theta_t=theta_seed, rho=rho, phi_form=phi_form, phi_params=phi_params)
    fitted_total_variance = ssvi_total_variance(log_moneyness, maturities, params)
    rmse = float(np.sqrt(np.mean(np.square(fitted_total_variance - target_total_variance))))
    return SSVIFitResult(
        params=params,
        success=bool(optimization.success),
        rmse=rmse,
        objective=float(optimization.fun),
        iterations=int(getattr(optimization, "nit", 0)),
    )


def calibrate_ssvi(
    panel: pd.DataFrame,
    phi_form: PhiForm = "power_law",
    *,
    init_params: Mapping[str, float] | None = None,
    bounds: Mapping[str, Sequence[float]] | None = None,
    optimizer: str = "SLSQP",
    min_quotes_per_smile: int = 7,
    maxiter: int = 400,
    weighting: str = "vega",
    spread_floor: float = 1e-6,
) -> SSVIParams:
    """Calibrate SSVI parameters and return the fitted surface parameters."""

    return fit_ssvi_surface(
        panel,
        phi_form=phi_form,
        init_params=init_params,
        bounds=bounds,
        optimizer=optimizer,
        min_quotes_per_smile=min_quotes_per_smile,
        maxiter=maxiter,
        weighting=weighting,
        spread_floor=spread_floor,
    ).params


def ssvi_to_raw_svi_slice(ttm: float, params: SSVIParams) -> RawSVIParams:
    """Map an SSVI slice to raw-SVI parameters using Gatheral-Jacquier (2014, Lemma 4.1)."""

    theta = float(_evaluate_theta(ttm, params)[0])
    rho = float(np.clip(params.rho, -_RHO_LIMIT, _RHO_LIMIT))
    phi_value = float(phi_theta(theta, params))
    if phi_value <= 0:
        raise ValueError("phi(theta) must be strictly positive to convert SSVI to raw SVI.")
    sqrt_one_minus_rho_sq = float(np.sqrt(max(1.0 - rho**2, 1e-12)))
    return {
        "a": 0.5 * theta * (1.0 - rho**2),
        "b": 0.5 * theta * phi_value,
        "rho": rho,
        "m": -rho / phi_value,
        "sigma": sqrt_one_minus_rho_sq / phi_value,
    }
