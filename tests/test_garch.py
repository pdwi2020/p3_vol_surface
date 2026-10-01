from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from p3.garch import GARCH11, fit_egarch


def _simulate_garch(n: int = 2000, omega: float = 0.02, alpha: float = 0.08, beta: float = 0.90, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    h = np.empty(n, dtype=float)
    eps = np.empty(n, dtype=float)
    h[0] = omega / (1.0 - alpha - beta)
    eps[0] = rng.normal(0.0, math.sqrt(h[0]))
    for idx in range(1, n):
        h[idx] = omega + alpha * eps[idx - 1] ** 2 + beta * h[idx - 1]
        eps[idx] = rng.normal(0.0, math.sqrt(h[idx]))
    dates = pd.bdate_range("2020-01-02", periods=n)
    return pd.Series(eps, index=dates)


def _simulate_egarch(
    n: int = 1800,
    omega: float = -0.20,
    alpha: float = 0.18,
    beta: float = 0.95,
    gamma: float = -0.25,
    seed: int = 123,
) -> pd.Series:
    rng = np.random.default_rng(seed)
    log_var = np.empty(n, dtype=float)
    eps = np.empty(n, dtype=float)
    log_var[0] = math.log(0.04)
    eps[0] = rng.normal(0.0, math.sqrt(math.exp(log_var[0])))
    expectation_abs_z = math.sqrt(2.0 / math.pi)
    for idx in range(1, n):
        z_prev = eps[idx - 1] / math.sqrt(math.exp(log_var[idx - 1]))
        log_var[idx] = omega + beta * log_var[idx - 1] + alpha * (abs(z_prev) - expectation_abs_z) + gamma * z_prev
        eps[idx] = rng.normal(0.0, math.sqrt(math.exp(log_var[idx])))
    dates = pd.bdate_range("2021-01-04", periods=n)
    return pd.Series(eps, index=dates)


def test_garch_mle_recovers_synthetic_parameters():
    returns = _simulate_garch()
    model = GARCH11().fit(returns)
    params = model.params()
    assert abs(params["omega"] - 0.02) < 0.10
    assert abs(params["alpha"] - 0.08) < 0.10
    assert abs(params["beta"] - 0.90) < 0.10


def test_persistence_is_less_than_one():
    returns = _simulate_garch()
    model = GARCH11().fit(returns)
    assert model.persistence() < 1.0


def test_log_likelihood_is_finite_and_negative():
    returns = _simulate_garch()
    model = GARCH11().fit(returns)
    loglik = model.log_likelihood()
    assert np.isfinite(loglik)
    assert loglik < 0.0


def test_near_nonstationary_start_is_handled():
    returns = _simulate_garch(alpha=0.12, beta=0.86, seed=9)
    model = GARCH11().fit(returns)
    assert model.persistence() < 1.0
    assert np.isfinite(model.log_likelihood())


def test_forecast_shapes_for_short_and_long_horizons():
    returns = _simulate_garch()
    model = GARCH11().fit(returns)
    assert model.forecast(1).shape == (1,)
    assert model.forecast(10).shape == (10,)


def test_egarch_captures_leverage_effect():
    returns = _simulate_egarch()
    fit = fit_egarch(returns)
    assert fit["gamma"] < 0.0
    baseline_log_var = math.log(float(np.median(fit["conditional_variance"])))
    expectation_abs_z = math.sqrt(2.0 / math.pi)
    pos = math.exp(fit["omega"] + fit["beta"] * baseline_log_var + fit["alpha"] * (2.0 - expectation_abs_z) + fit["gamma"] * 2.0)
    neg = math.exp(fit["omega"] + fit["beta"] * baseline_log_var + fit["alpha"] * (2.0 - expectation_abs_z) + fit["gamma"] * -2.0)
    assert neg > pos


def test_garch_requires_enough_observations():
    returns = pd.Series([0.01, -0.01, 0.02], index=pd.bdate_range("2024-01-02", periods=3))
    with pytest.raises(ValueError):
        GARCH11().fit(returns)


def test_parameter_transform_survives_extreme_optimizer_steps():
    """L-BFGS-B reaches these arguments on some platforms but not others."""
    extreme = [
        np.array([1368.54403641, -2032.26432215, -1452.21395205]),
        np.array([800.0, 900.0, -900.0]),
        np.array([-800.0, -900.0, 900.0]),
        np.array([1e6, 1e6, 1e6]),
        np.array([-1e6, -1e6, -1e6]),
    ]
    for theta in extreme:
        omega, alpha, beta = GARCH11._transform_params(theta)
        assert np.isfinite([omega, alpha, beta]).all()
        assert omega >= 0 and 0 <= alpha and 0 <= beta
        assert alpha + beta <= 0.999 + 1e-12


def test_parameter_transform_matches_the_plain_exponential_form():
    """The clamp and softmax shift are identities wherever exp does not overflow."""
    rng = np.random.default_rng(11)
    for theta in rng.uniform(-50, 50, size=(200, 3)):
        exp_alpha, exp_beta = math.exp(theta[1]), math.exp(theta[2])
        scale = 1.0 + exp_alpha + exp_beta
        expected = (math.exp(theta[0]), 0.999 * exp_alpha / scale, 0.999 * exp_beta / scale)
        assert GARCH11._transform_params(theta) == pytest.approx(expected, rel=1e-12)
