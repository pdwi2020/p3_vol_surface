"""GARCH-family realized-volatility baselines."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _coerce_returns(returns: pd.Series) -> pd.Series:
    if not isinstance(returns, pd.Series):
        raise TypeError("returns must be a pandas Series.")
    values = pd.to_numeric(returns, errors="coerce").astype(float)
    clean = values.loc[np.isfinite(values)]
    if clean.empty:
        raise ValueError("returns must contain at least one finite observation.")
    if len(clean) < 20:
        raise ValueError("returns must contain at least 20 observations.")
    return clean


def _garch_variances(omega: float, alpha: float, beta: float, eps: np.ndarray) -> np.ndarray:
    var = np.empty_like(eps, dtype=float)
    unconditional = omega / max(1.0 - alpha - beta, 1e-6)
    var[0] = max(np.var(eps, ddof=1), unconditional, 1e-8)
    for idx in range(1, len(eps)):
        var[idx] = max(omega + alpha * eps[idx - 1] ** 2 + beta * var[idx - 1], 1e-10)
    return var


def _egarch_variances(omega: float, alpha: float, beta: float, gamma: float, eps: np.ndarray) -> np.ndarray:
    expectation_abs_z = math.sqrt(2.0 / math.pi)
    log_var = np.empty_like(eps, dtype=float)
    initial_var = max(np.var(eps, ddof=1), 1e-8)
    log_var[0] = math.log(initial_var)
    for idx in range(1, len(eps)):
        z_prev = eps[idx - 1] / math.sqrt(math.exp(log_var[idx - 1]))
        log_var[idx] = omega + beta * log_var[idx - 1] + alpha * (abs(z_prev) - expectation_abs_z) + gamma * z_prev
    return np.exp(log_var)


# math.exp overflows a float64 above roughly 709.78.
MAX_EXPONENT = 700.0


class GARCH11:
    def __init__(self, mean_model: str = "constant"):
        if mean_model not in {"constant", "zero"}:
            raise ValueError("mean_model must be 'constant' or 'zero'.")
        self.mean_model = mean_model
        self._fitted = False

    @staticmethod
    def _transform_params(theta: np.ndarray) -> tuple[float, float, float]:
        """Map an unconstrained vector to (omega, alpha, beta) without overflow.

        L-BFGS-B explores far from its start and, on some platforms, reaches
        exponent arguments past the float64 limit. Clamping omega's exponent
        and shifting the persistence softmax by its largest argument keeps the
        map total. Both are algebraic identities wherever the plain form was
        finite, and the clamped region already carries an astronomically poor
        likelihood, so the optimizer still leaves it.
        """
        omega = math.exp(min(float(theta[0]), MAX_EXPONENT))
        shift = max(0.0, float(theta[1]), float(theta[2]))
        exp_alpha = math.exp(float(theta[1]) - shift)
        exp_beta = math.exp(float(theta[2]) - shift)
        scale = math.exp(-shift) + exp_alpha + exp_beta
        alpha = 0.999 * exp_alpha / scale
        beta = 0.999 * exp_beta / scale
        return omega, alpha, beta

    @staticmethod
    def _inverse_transform(omega: float, alpha: float, beta: float) -> np.ndarray:
        residual = max(0.999 - alpha - beta, 1e-6)
        return np.array([math.log(max(omega, 1e-8)), math.log(alpha / residual), math.log(beta / residual)], dtype=float)

    def fit(self, returns: pd.Series) -> "GARCH11":
        self._fitted = False
        self.fit_success_ = False
        series = _coerce_returns(returns)
        self.returns_ = series
        self.mu_ = float(series.mean()) if self.mean_model == "constant" else 0.0
        eps = series.to_numpy(dtype=float) - self.mu_
        sample_var = max(np.var(eps, ddof=1), 1e-6)
        x0 = self._inverse_transform(0.05 * sample_var, 0.08, 0.90)

        def objective(theta: np.ndarray) -> float:
            omega, alpha, beta = self._transform_params(theta)
            variances = _garch_variances(omega, alpha, beta, eps)
            loglik = -0.5 * np.sum(np.log(2.0 * math.pi) + np.log(variances) + eps**2 / variances)
            return float(-loglik)

        result = minimize(objective, x0=x0, method="L-BFGS-B")
        self.fit_success_ = bool(result.success and np.isfinite(result.x).all() and np.isfinite(result.fun))
        self.fit_message_ = str(result.message)
        theta = result.x if self.fit_success_ else x0
        self.omega_, self.alpha_, self.beta_ = self._transform_params(theta)
        self.conditional_variance_ = _garch_variances(self.omega_, self.alpha_, self.beta_, eps)
        self.eps_ = eps
        self.loglik_ = -objective(theta)
        self._fitted = True
        return self

    def forecast(self, horizon: int = 1) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("GARCH11 must be fit before forecasting.")
        if horizon <= 0:
            raise ValueError("horizon must be positive.")
        forecasts = np.empty(horizon, dtype=float)
        persistence = self.persistence()
        next_var = self.omega_ + self.alpha_ * self.eps_[-1] ** 2 + self.beta_ * self.conditional_variance_[-1]
        long_run = self.omega_ / max(1.0 - persistence, 1e-8)
        for step in range(horizon):
            if step == 0:
                forecasts[step] = next_var
            else:
                forecasts[step] = long_run + (persistence ** step) * (next_var - long_run)
        return forecasts

    def log_likelihood(self) -> float:
        if not self._fitted:
            raise RuntimeError("GARCH11 must be fit before reading the log-likelihood.")
        return float(self.loglik_)

    def params(self) -> dict[str, float]:
        if not self._fitted:
            raise RuntimeError("GARCH11 must be fit before reading parameters.")
        return {"omega": float(self.omega_), "alpha": float(self.alpha_), "beta": float(self.beta_)}

    def persistence(self) -> float:
        if not self._fitted:
            raise RuntimeError("GARCH11 must be fit before reading persistence.")
        return float(self.alpha_ + self.beta_)


def fit_egarch(returns: pd.Series) -> dict[str, float | np.ndarray]:
    """Fit a Gaussian EGARCH(1,1) with a constant mean."""

    series = _coerce_returns(returns)
    mu = float(series.mean())
    eps = series.to_numpy(dtype=float) - mu
    sample_var = max(np.var(eps, ddof=1), 1e-6)
    x0 = np.array([math.log(sample_var) * 0.05, math.log(0.92 / (1.0 - 0.92)), 0.10, -0.10], dtype=float)

    def objective(theta: np.ndarray) -> float:
        omega = theta[0]
        beta = math.tanh(theta[1])
        alpha = theta[2]
        gamma = theta[3]
        variances = _egarch_variances(omega, alpha, beta, gamma, eps)
        loglik = -0.5 * np.sum(np.log(2.0 * math.pi) + np.log(variances) + eps**2 / variances)
        return float(-loglik)

    result = minimize(objective, x0=x0, method="L-BFGS-B")
    theta = result.x if result.success else x0
    omega = float(theta[0])
    beta = float(math.tanh(theta[1]))
    alpha = float(theta[2])
    gamma = float(theta[3])
    variances = _egarch_variances(omega, alpha, beta, gamma, eps)
    return {
        "mu": mu,
        "omega": omega,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "log_likelihood": float(-objective(theta)),
        "conditional_variance": variances,
    }
