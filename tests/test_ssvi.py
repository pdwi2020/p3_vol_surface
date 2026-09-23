from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from p3.data_loader import load_synthetic_fixture
from p3.no_arb_checks import calendar_check
from p3.ssvi import SSVIParams, calibrate_ssvi, fit_ssvi_surface, ssvi_to_raw_svi_slice, ssvi_total_variance
from p3.svi_calibration import SVICalibrator, svi_total_variance


def _fit_kwargs(base_config, *, phi_form: str = "power_law", maxiter: int = 300) -> dict[str, object]:
    return {
        "phi_form": phi_form,
        "init_params": base_config.calibration.ssvi_init_params.model_dump(by_alias=True),
        "bounds": base_config.calibration.bounds,
        "optimizer": base_config.calibration.optimizer,
        "min_quotes_per_smile": base_config.calibration.min_quotes_per_smile,
        "maxiter": maxiter,
    }


def _synthetic_ssvi_panel(
    params: SSVIParams,
    *,
    date: str = "2024-01-02",
    log_moneyness: np.ndarray | None = None,
    noise_scale: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    k_grid = np.asarray(log_moneyness if log_moneyness is not None else np.linspace(-0.25, 0.25, 31), dtype=float)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    trade_date = pd.Timestamp(date)
    for ttm in sorted(params.theta_t):
        dte = int(round(ttm * 365.0))
        expiration = trade_date + pd.Timedelta(days=dte)
        total_variance = ssvi_total_variance(k_grid, ttm, params)
        vols = np.sqrt(total_variance / ttm)
        if noise_scale > 0:
            vols = np.clip(vols * (1.0 + rng.normal(0.0, noise_scale, size=len(vols))), 0.03, None)
        for option_type in ("call", "put"):
            for k, implied_vol in zip(k_grid, vols, strict=True):
                rows.append(
                    {
                        "date": trade_date,
                        "expiration": expiration,
                        "dte": dte,
                        "ttm": float(ttm),
                        "spot": 100.0,
                        "forward": 100.0,
                        "option_type": option_type,
                        "log_moneyness": float(k),
                        "implied_vol": float(implied_vol),
                    }
                )
    return pd.DataFrame(rows)


def _synthetic_raw_panel(
    thetas: list[float],
    *,
    date: str = "2024-01-02",
    dtes: list[int] | None = None,
    log_moneyness: np.ndarray | None = None,
) -> pd.DataFrame:
    expiry_days = dtes or [21, 42, 63, 84]
    k_grid = np.asarray(log_moneyness if log_moneyness is not None else np.linspace(-0.25, 0.25, 21), dtype=float)
    trade_date = pd.Timestamp(date)
    rows: list[dict[str, object]] = []
    for theta, dte in zip(thetas, expiry_days, strict=True):
        ttm = dte / 365.0
        raw_params = {"a": theta - 0.00125, "b": 0.01, "rho": -0.35, "m": -0.02, "sigma": 0.12}
        expiration = trade_date + pd.Timedelta(days=dte)
        total_variance = svi_total_variance(k_grid, raw_params)
        vols = np.sqrt(total_variance / ttm)
        for option_type in ("call", "put"):
            for k, implied_vol in zip(k_grid, vols, strict=True):
                rows.append(
                    {
                        "date": trade_date,
                        "expiration": expiration,
                        "dte": dte,
                        "ttm": ttm,
                        "spot": 100.0,
                        "forward": 100.0,
                        "option_type": option_type,
                        "log_moneyness": float(k),
                        "implied_vol": float(implied_vol),
                    }
                )
    return pd.DataFrame(rows)


def _calendar_frame(panel: pd.DataFrame, params: SSVIParams) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    date_value = pd.Timestamp(panel["date"].iloc[0])
    for expiration, smile_df in panel.groupby("expiration", sort=True):
        rows.append(
            {
                "date": date_value,
                "expiration": pd.Timestamp(expiration),
                "ttm": float(smile_df["ttm"].iloc[0]),
                "forward": float(smile_df["forward"].iloc[0]),
                **ssvi_to_raw_svi_slice(float(smile_df["ttm"].iloc[0]), params),
            }
        )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("weighting", ["vega", "inverse_spread"])
def test_ssvi_round_trip(base_config, weighting):
    true_params = SSVIParams(
        theta_t={21 / 365.0: 0.018, 42 / 365.0: 0.023, 63 / 365.0: 0.0275, 84 / 365.0: 0.031},
        rho=-0.45,
        phi_form="power_law",
        phi_params={"eta": 0.75, "gamma": 0.22},
    )
    panel = _synthetic_ssvi_panel(true_params).assign(bid=10.0, ask=10.1)

    fit = fit_ssvi_surface(panel, weighting=weighting, **_fit_kwargs(base_config, maxiter=400))

    assert fit.success is True
    assert fit.rmse < 5e-4
    assert fit.params.rho == pytest.approx(true_params.rho, abs=0.1)
    assert fit.params.phi_params["eta"] == pytest.approx(true_params.phi_params["eta"], abs=0.12)
    assert fit.params.phi_params["gamma"] == pytest.approx(true_params.phi_params["gamma"], abs=0.1)
    for ttm, theta in true_params.theta_t.items():
        assert fit.params.theta_t[ttm] == pytest.approx(theta, abs=1e-3)


def test_ssvi_calendar_no_arb(base_config):
    panel, _ = load_synthetic_fixture(base_config)
    pass_flags = []
    for date in sorted(panel["date"].unique())[:8]:
        date_df = panel.loc[panel["date"] == date].copy()
        params = calibrate_ssvi(date_df, **_fit_kwargs(base_config, maxiter=250))
        calendar = calendar_check(_calendar_frame(date_df, params))
        pass_flags.append(calendar["calendar_pass"])
    assert float(np.mean(pass_flags)) == 1.0


def test_theta_monotone(base_config):
    panel = _synthetic_raw_panel([0.020, 0.017, 0.024, 0.028])
    params = calibrate_ssvi(panel, **_fit_kwargs(base_config, maxiter=300))
    theta_values = np.asarray(list(params.theta_t.values()), dtype=float)
    assert np.all(np.diff(theta_values) >= -1e-12)


def test_ssvi_rmse_vs_svi(base_config):
    true_params = SSVIParams(
        theta_t={21 / 365.0: 0.018, 42 / 365.0: 0.023, 63 / 365.0: 0.0275, 84 / 365.0: 0.031},
        rho=-0.45,
        phi_form="power_law",
        phi_params={"eta": 0.75, "gamma": 0.22},
    )
    panel = _synthetic_ssvi_panel(
        true_params,
        log_moneyness=np.asarray(base_config.grid.log_moneyness, dtype=float),
        noise_scale=0.01,
        seed=11,
    )

    ssvi_fit = fit_ssvi_surface(panel, **_fit_kwargs(base_config, maxiter=300))
    ssvi_sq_error = []
    for expiration, smile_df in panel.groupby("expiration", sort=True):
        smile = smile_df.sort_values("log_moneyness").drop_duplicates(subset=["log_moneyness"])
        raw_params = ssvi_to_raw_svi_slice(float(smile["ttm"].iloc[0]), ssvi_fit.params)
        target = np.square(smile["implied_vol"].to_numpy(dtype=float)) * float(smile["ttm"].iloc[0])
        fitted = svi_total_variance(smile["log_moneyness"].to_numpy(dtype=float), raw_params)
        ssvi_sq_error.extend(np.square(fitted - target))
    ssvi_rmse = float(np.sqrt(np.mean(ssvi_sq_error)))

    calibrator = SVICalibrator(
        bounds=base_config.calibration.bounds,
        optimizer=base_config.calibration.optimizer,
        min_quotes_per_smile=base_config.calibration.min_quotes_per_smile,
        maxiter=base_config.calibration.maxiter,
    )
    svi_fit = calibrator.fit(panel)
    svi_sq_error = []
    for _, row in svi_fit.iterrows():
        smile = panel.loc[panel["expiration"] == row["expiration"]].sort_values("log_moneyness").drop_duplicates(subset=["log_moneyness"])
        target = np.square(smile["implied_vol"].to_numpy(dtype=float)) * float(smile["ttm"].iloc[0])
        fitted = svi_total_variance(smile["log_moneyness"].to_numpy(dtype=float), row)
        svi_sq_error.extend(np.square(fitted - target))
    svi_rmse = float(np.sqrt(np.mean(svi_sq_error)))

    assert ssvi_rmse <= 2.0 * svi_rmse


def test_rho_bounds(base_config):
    near_boundary = SSVIParams(
        theta_t={21 / 365.0: 0.017, 42 / 365.0: 0.021, 63 / 365.0: 0.025, 84 / 365.0: 0.029},
        rho=-0.995,
        phi_form="power_law",
        phi_params={"eta": 0.7, "gamma": 0.18},
    )
    panel = _synthetic_ssvi_panel(near_boundary, noise_scale=0.02, seed=23)
    params = calibrate_ssvi(panel, **_fit_kwargs(base_config, maxiter=300))
    assert -0.999 <= params.rho <= 0.999


def test_ssvi_to_raw_svi_slice_matches_surface():
    params = SSVIParams(
        theta_t={21 / 365.0: 0.020, 42 / 365.0: 0.024, 84 / 365.0: 0.030},
        rho=-0.3,
        phi_form="heston_like",
        phi_params={"lambda": 2.4},
    )
    k_grid = np.linspace(-0.3, 0.3, 13)
    for ttm in params.theta_t:
        raw_params = ssvi_to_raw_svi_slice(ttm, params)
        ssvi_values = ssvi_total_variance(k_grid, ttm, params)
        raw_values = svi_total_variance(k_grid, raw_params)
        assert np.allclose(ssvi_values, raw_values, atol=1e-10)


def test_heston_like_fit_produces_valid_surface(base_config):
    true_params = SSVIParams(
        theta_t={21 / 365.0: 0.019, 42 / 365.0: 0.024, 63 / 365.0: 0.028, 84 / 365.0: 0.032},
        rho=-0.25,
        phi_form="heston_like",
        phi_params={"lambda": 2.5},
    )
    panel = _synthetic_ssvi_panel(true_params, noise_scale=0.005, seed=13)
    fit = fit_ssvi_surface(panel, **_fit_kwargs(base_config, phi_form="heston_like", maxiter=350))
    assert fit.success is True
    assert fit.params.phi_form == "heston_like"
    assert fit.params.phi_params["lambda"] > 0
    assert fit.rmse < 1e-3


def test_ssvi_requires_three_expirations(base_config):
    true_params = SSVIParams(
        theta_t={21 / 365.0: 0.018, 42 / 365.0: 0.023},
        rho=-0.4,
        phi_form="power_law",
        phi_params={"eta": 0.8, "gamma": 0.2},
    )
    panel = _synthetic_ssvi_panel(true_params)
    with pytest.raises(ValueError, match="at least three expirations"):
        calibrate_ssvi(panel, **_fit_kwargs(base_config))


def test_degenerate_theta_rejected(base_config):
    flat_params = SSVIParams(
        theta_t={21 / 365.0: 0.020, 42 / 365.0: 0.020, 63 / 365.0: 0.020, 84 / 365.0: 0.020},
        rho=-0.35,
        phi_form="power_law",
        phi_params={"eta": 0.7, "gamma": 0.2},
    )
    panel = _synthetic_ssvi_panel(flat_params)
    with pytest.raises(ValueError, match="flat across expiries"):
        calibrate_ssvi(panel, **_fit_kwargs(base_config))
