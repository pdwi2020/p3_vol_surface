"""Pipeline for rough-volatility baseline comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from p3.config import P3Config, load_config
from p3.data_loader import load_option_panel
from p3.garch import GARCH11
from p3.rbergomi import calibrate_rbergomi_to_smile, variance_swap_rbergomi
from p3.realized_vol import _har_design


def _coerce_config(config) -> P3Config:
    if isinstance(config, P3Config):
        return config
    if isinstance(config, (str, Path)):
        return load_config(config)
    return P3Config.model_validate(config)


def _har_next_day_forecast(rv_history: pd.Series) -> float:
    X, y = _har_design(rv_history, daily=1, weekly=5, monthly=22)
    if X.empty:
        return float("nan")
    design = np.column_stack([np.ones(len(X)), X.to_numpy(dtype=float)])
    coeffs, *_ = np.linalg.lstsq(design, y.to_numpy(dtype=float), rcond=None)
    features = np.array(
        [
            1.0,
            float(rv_history.iloc[-1]),
            float(rv_history.rolling(5).mean().iloc[-1]),
            float(rv_history.rolling(22).mean().iloc[-1]),
        ],
        dtype=float,
    )
    if np.any(~np.isfinite(features)):
        return float("nan")
    return float(features @ coeffs)


def _rolling_har_rmse(rv_series: pd.Series, train_size: int) -> tuple[float, pd.Series]:
    forecasts: dict[pd.Timestamp, float] = {}
    for idx in range(train_size, len(rv_series)):
        history = rv_series.iloc[:idx]
        forecast = _har_next_day_forecast(history)
        if np.isfinite(forecast):
            forecasts[pd.Timestamp(rv_series.index[idx])] = float(forecast)
    forecast_series = pd.Series(forecasts, name="har_forecast").sort_index()
    actual = rv_series.reindex(forecast_series.index)
    rmse = float(np.sqrt(np.mean((forecast_series - actual) ** 2))) if not forecast_series.empty else float("nan")
    return rmse, forecast_series


def _rolling_garch_rmse(log_returns: pd.Series, train_size: int) -> tuple[float, pd.Series]:
    forecasts: dict[pd.Timestamp, float] = {}
    for idx in range(train_size, len(log_returns)):
        model = GARCH11().fit(log_returns.iloc[:idx])
        forecasts[pd.Timestamp(log_returns.index[idx])] = float(252.0 * model.forecast(1)[0])
    forecast_series = pd.Series(forecasts, name="garch_forecast").sort_index()
    actual = (252.0 * log_returns.reindex(forecast_series.index).pow(2)).rename("realized_variance")
    rmse = float(np.sqrt(np.mean((forecast_series - actual) ** 2))) if not forecast_series.empty else float("nan")
    return rmse, forecast_series


def _latest_calibration_slice(option_panel: pd.DataFrame, target_tenor_days: int, spot_index: pd.Index) -> tuple[pd.Timestamp, pd.Timestamp, pd.DataFrame]:
    panel = option_panel.copy()
    panel["date"] = pd.to_datetime(panel["date"]).dt.tz_localize(None).dt.normalize()
    dates = sorted(pd.Timestamp(date) for date in panel["date"].unique())
    calibration_date = max(date for date in dates if date in spot_index[:-1])
    next_date = pd.Timestamp(spot_index[spot_index.get_loc(calibration_date) + 1])
    slice_df = panel.loc[panel["date"] == calibration_date].copy()
    per_expiry = slice_df.groupby("expiration", sort=True)["dte"].first()
    chosen_expiry = (per_expiry - target_tenor_days).abs().idxmin()
    smile = slice_df.loc[slice_df["expiration"] == chosen_expiry].copy()
    if "option_type" in smile.columns and (smile["option_type"] == "call").any():
        smile = smile.loc[smile["option_type"] == "call"].copy()
    smile = smile.sort_values("strike").drop_duplicates(subset=["strike"])
    return calibration_date, next_date, smile


def run_rbergomi_pipeline(config, output_dir: str | Path) -> dict[str, object]:
    """Run HAR-RV, GARCH, and rough Bergomi next-day variance comparison."""

    cfg = _coerce_config(config)
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    option_panel, spot_series = load_option_panel(cfg)
    spot_series = pd.to_numeric(spot_series, errors="coerce").dropna().astype(float).sort_index()
    log_returns = np.log(spot_series).diff().dropna().rename("log_return")
    daily_rv = (252.0 * log_returns.pow(2)).rename("realized_variance")
    if len(daily_rv) < 30:
        raise ValueError("At least 30 daily realized-variance observations are required for the rough-vol pipeline.")

    train_size = max(int(len(daily_rv) * 0.7), 22)
    har_rmse, har_forecasts = _rolling_har_rmse(daily_rv, train_size)
    garch_rmse, garch_forecasts = _rolling_garch_rmse(log_returns, train_size)

    calibration_date, target_date, smile = _latest_calibration_slice(
        option_panel,
        target_tenor_days=cfg.evaluation.var_swap_tenor_days,
        spot_index=spot_series.index,
    )
    rb_params, rb_calibration_rmse = calibrate_rbergomi_to_smile(
        strikes=smile["strike"].to_numpy(dtype=float),
        ivs=smile["implied_vol"].to_numpy(dtype=float),
        T=float(smile["ttm"].iloc[0]),
        S0=float(smile["spot"].iloc[0]),
    )
    rb_forecast = variance_swap_rbergomi(T=1.0 / 252.0, H=rb_params["H"], eta=rb_params["eta"], xi0=rb_params["xi0"])
    har_latest = _har_next_day_forecast(daily_rv.loc[:calibration_date])
    garch_latest = float(252.0 * GARCH11().fit(log_returns.loc[:calibration_date]).forecast(1)[0])
    actual_next_day = float(daily_rv.loc[target_date])

    payload = {
        "calibration_date": calibration_date.strftime("%Y-%m-%d"),
        "target_date": target_date.strftime("%Y-%m-%d"),
        "n_realized_variance_obs": int(len(daily_rv)),
        "rolling_rmse": {
            "har_rv": har_rmse,
            "garch11": garch_rmse,
            "rbergomi": float(abs(rb_forecast - actual_next_day)),
        },
        "latest_forecasts": {
            "har_rv": float(har_latest),
            "garch11": float(garch_latest),
            "rbergomi": float(rb_forecast),
        },
        "actual_next_day_variance": actual_next_day,
        "latest_point_rmse": {
            "har_rv": float(abs(har_latest - actual_next_day)),
            "garch11": float(abs(garch_latest - actual_next_day)),
            "rbergomi": float(abs(rb_forecast - actual_next_day)),
        },
        "har_forecast_count": int(len(har_forecasts)),
        "garch_forecast_count": int(len(garch_forecasts)),
        "rbergomi_calibration": {
            "expiry": pd.Timestamp(smile["expiration"].iloc[0]).strftime("%Y-%m-%d"),
            "ttm": float(smile["ttm"].iloc[0]),
            "n_quotes": int(len(smile)),
            "rmse": float(rb_calibration_rmse),
            "params": rb_params,
        },
    }
    output_path = output_root / "rough_vol_forecast_comparison.json"
    output_path.write_text(json.dumps(payload, indent=2, default=str))
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    output_dir = args.output_dir if args.output_dir is not None else config.results_path("rough_vol")
    print(json.dumps(run_rbergomi_pipeline(config, output_dir)))


if __name__ == "__main__":
    main()
