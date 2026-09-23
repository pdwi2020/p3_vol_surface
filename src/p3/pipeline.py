"""End-to-end pipeline for the P3 free-data volatility surface MVP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from p3.config import P3Config, ensure_run_directories, load_config
from p3.data_loader import load_option_panel
from p3.evaluation import directional_accuracy, no_arb_pass_rates, surface_rmse, var_swap_pnl
from p3.forecaster import AR1Forecaster, HARForecaster, MLPForecaster
from p3.no_arb_checks import butterfly_check, calendar_check
from p3.ssvi import fit_ssvi_surface, ssvi_to_raw_svi_slice
from p3.surface_pca import SurfacePCA
from p3.svi_calibration import SVICalibrator, svi_total_variance

matplotlib.use("Agg")


def _write_json(payload: dict[str, object], path: Path) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str))


def _evaluate_no_arb(calibration_df: pd.DataFrame, log_moneyness_grid: list[float]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | int]]:
    dense_grid = np.linspace(min(-2.0, min(log_moneyness_grid)), max(2.0, max(log_moneyness_grid)), 801)
    smile_rows = []
    for _, row in calibration_df.iterrows():
        butterfly = butterfly_check(row, forward=float(row["forward"]), ttm=float(row["ttm"]), k_grid=dense_grid)
        smile_rows.append(
            {
                "date": pd.Timestamp(row["date"]),
                "expiration": pd.Timestamp(row["expiration"]),
                "dte": int(row["dte"]),
                "fit_rmse": float(row["fit_rmse"]),
                **butterfly,
            }
        )
    smile_checks = pd.DataFrame(smile_rows).sort_values(["date", "expiration"]).reset_index(drop=True)

    calendar_rows = []
    for date, date_df in calibration_df.groupby("date", sort=True):
        summary = calendar_check(date_df, k_grid=dense_grid)
        calendar_rows.append({"date": pd.Timestamp(date), **summary})
    calendar_checks = pd.DataFrame(calendar_rows).sort_values("date").reset_index(drop=True)
    summary = no_arb_pass_rates(smile_checks, calendar_checks)
    return smile_checks, calendar_checks, summary


def _calibrate_svi_panel(config: P3Config, option_panel: pd.DataFrame) -> pd.DataFrame:
    calibrator = SVICalibrator(
        bounds=config.calibration.bounds,
        optimizer=config.calibration.optimizer,
        min_quotes_per_smile=config.calibration.min_quotes_per_smile,
        maxiter=config.calibration.maxiter,
        weighting=config.calibration.weighting,
        spread_floor=config.calibration.spread_floor,
    )
    return calibrator.fit(option_panel)


def _calibrate_ssvi_panel(config: P3Config, option_panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int | str | bool | pd.Timestamp]] = []
    init_params = config.calibration.ssvi_init_params.model_dump(by_alias=True)
    for date, date_df in option_panel.groupby("date", sort=True):
        fit = fit_ssvi_surface(
            date_df,
            phi_form=config.calibration.phi_form,
            init_params=init_params,
            bounds=config.calibration.bounds,
            optimizer=config.calibration.optimizer,
            min_quotes_per_smile=config.calibration.min_quotes_per_smile,
            maxiter=config.calibration.maxiter,
            weighting=config.calibration.weighting,
            spread_floor=config.calibration.spread_floor,
        )
        for expiration, smile_df in date_df.groupby("expiration", sort=True):
            smile = smile_df.sort_values("log_moneyness").drop_duplicates(subset=["log_moneyness"])
            raw_params = ssvi_to_raw_svi_slice(float(smile["ttm"].iloc[0]), fit.params)
            target_total_variance = np.square(smile["implied_vol"].to_numpy(dtype=float)) * float(smile["ttm"].iloc[0])
            fitted_total_variance = svi_total_variance(smile["log_moneyness"].to_numpy(dtype=float), raw_params)
            row: dict[str, float | int | str | bool | pd.Timestamp] = {
                "date": pd.Timestamp(date),
                "expiration": pd.Timestamp(expiration),
                "dte": int(smile["dte"].iloc[0]),
                "ttm": float(smile["ttm"].iloc[0]),
                "spot": float(smile["spot"].iloc[0]),
                "forward": float(smile["forward"].iloc[0]),
                "discount_factor": float(smile["discount_factor"].iloc[0]) if "discount_factor" in smile else 1.0,
                "weighting": config.calibration.weighting,
                "quote_count": int(len(smile)),
                "fit_success": fit.success,
                "fit_rmse": float(np.sqrt(np.mean(np.square(fitted_total_variance - target_total_variance)))),
                "objective": fit.objective,
                "iterations": fit.iterations,
                "ssvi_theta": float(fit.params.theta_t[float(smile["ttm"].iloc[0])]),
                "ssvi_rho": float(fit.params.rho),
                "ssvi_phi_form": fit.params.phi_form,
            }
            for name, value in fit.params.phi_params.items():
                row[f"ssvi_{name}"] = float(value)
            row.update(raw_params)
            rows.append(row)
    if not rows:
        raise ValueError("No SSVI surfaces were calibrated. Check the option panel and calibration filters.")
    return pd.DataFrame(rows).sort_values(["date", "expiration"]).reset_index(drop=True)


def _split_dataset(dataset, train_fraction: float):
    split_idx = max(int(len(dataset.X) * train_fraction), 1)
    if split_idx >= len(dataset.X):
        split_idx = len(dataset.X) - 1
    return (
        dataset.X.iloc[:split_idx].copy(),
        dataset.X.iloc[split_idx:].copy(),
        dataset.y.iloc[:split_idx].copy(),
        dataset.y.iloc[split_idx:].copy(),
        dataset.target_dates.iloc[:split_idx].copy(),
        dataset.target_dates.iloc[split_idx:].copy(),
    )


def _origin_to_target_surfaces(
    *,
    surfaces: pd.DataFrame,
    predicted_changes: pd.DataFrame,
    actual_changes: pd.DataFrame,
    target_dates: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    target_index = pd.Index(pd.to_datetime(target_dates.to_list()))
    previous_surfaces = surfaces.shift(1).loc[target_index]
    predicted_surfaces = pd.DataFrame(
        previous_surfaces.to_numpy(dtype=float) + predicted_changes.to_numpy(dtype=float),
        index=target_index,
        columns=previous_surfaces.columns,
    )
    actual_surfaces = pd.DataFrame(
        previous_surfaces.to_numpy(dtype=float) + actual_changes.to_numpy(dtype=float),
        index=target_index,
        columns=previous_surfaces.columns,
    )
    return predicted_surfaces, actual_surfaces


def _forecast_models(config: P3Config, surfaces: pd.DataFrame, pca: SurfacePCA, scores: pd.DataFrame, spot_series: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    models = {
        "ar1": AR1Forecaster(horizon_days=config.forecast.horizon_days),
        "har": HARForecaster(horizon_days=config.forecast.horizon_days),
        "mlp": MLPForecaster(
            horizon_days=config.forecast.horizon_days,
            lookback_days=config.forecast.lookback_days,
            hidden_layer_sizes=tuple(config.forecast.mlp_hidden_layer_sizes),
            max_iter=config.forecast.mlp_max_iter,
            random_state=config.simulation.seed,
        ),
    }

    metric_rows = []
    pnl_frames = []
    center_column = pca.center_column(config.evaluation.var_swap_tenor_days)

    for model_name, model in models.items():
        dataset = model.build_design(scores)
        if len(dataset.X) < 12:
            raise ValueError(f"Not enough observations to forecast with {model_name}.")
        X_train, X_test, y_train, y_test, _, target_dates_test = _split_dataset(dataset, config.forecast.train_fraction)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        predicted_change_surfaces = pca.reconstruct_changes(predictions)
        actual_change_surfaces = pca.reconstruct_changes(y_test)
        predicted_surfaces, actual_surfaces = _origin_to_target_surfaces(
            surfaces=surfaces,
            predicted_changes=predicted_change_surfaces,
            actual_changes=actual_change_surfaces,
            target_dates=target_dates_test,
        )
        pnl_df = var_swap_pnl(
            predicted_surfaces=predicted_surfaces,
            actual_surfaces=surfaces,
            spot_series=spot_series,
            forecast_horizon_days=config.forecast.horizon_days,
            tenor_days=config.evaluation.var_swap_tenor_days,
            surface_column=center_column,
        )
        pnl_df.insert(0, "model", model_name)
        pnl_frames.append(pnl_df.reset_index(drop=True))

        pnl_std = float(pnl_df["pnl"].std()) if len(pnl_df) > 1 else 0.0
        metric_rows.append(
            {
                "model": model_name,
                "n_train": int(len(X_train)),
                "n_test": int(len(X_test)),
                "factor_rmse": float(np.sqrt(np.mean((y_test.to_numpy(dtype=float) - predictions.to_numpy(dtype=float)) ** 2))),
                "factor_directional_accuracy": directional_accuracy(y_test, predictions),
                "surface_rmse": surface_rmse(actual_surfaces, predicted_surfaces),
                "varswap_mean_pnl": float(pnl_df["pnl"].mean()) if not pnl_df.empty else 0.0,
                "varswap_sharpe": float((pnl_df["pnl"].mean() / pnl_std) * np.sqrt(252.0)) if pnl_std > 0 else 0.0,
                "varswap_hit_rate": float((pnl_df["pnl"] > 0).mean()) if not pnl_df.empty else 0.0,
            }
        )

    metrics_df = pd.DataFrame(metric_rows).sort_values(["surface_rmse", "factor_rmse"]).reset_index(drop=True)
    best_model = str(metrics_df.iloc[0]["model"])
    pnl_df = pd.concat(pnl_frames, ignore_index=True)
    return metrics_df, pnl_df, best_model


def _plot_explained_variance(pca: SurfacePCA, output_path: Path, *, synthetic: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ratios = pca.explained_variance_ratio()
    ax.bar([f"PC{i + 1}" for i in range(len(ratios))], ratios, color="#1f77b4")
    ax.set_ylabel("Explained Variance Ratio")
    ax.set_title("Synthetic test: PCA Explained Variance" if synthetic else "P3 PCA Explained Variance")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_varswap_proxy(varswap_df: pd.DataFrame, output_path: Path, *, synthetic: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for model_name, model_df in varswap_df.groupby("model", sort=True):
        plotted = model_df.copy()
        plotted["target_date"] = pd.to_datetime(plotted["target_date"])
        ax.plot(plotted["target_date"], plotted["cumulative_pnl"], label=model_name)
    ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Synthetic test: Variance Proxy PnL" if synthetic else "Variance-Swap Proxy Cumulative PnL")
    ax.set_ylabel("Cumulative Proxy PnL")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _write_alpha_trace(config: P3Config, summary: dict[str, object]) -> None:
    blueprint = {"run_name": config.run_name, "forward_method": "put_call_parity",
                 "iv_method": "black76_mid", "summary": summary}
    run_blueprint_path = config.alpha_trace_path("blueprint.json")
    _write_json(blueprint, run_blueprint_path)
    _write_json(blueprint, config.paths.alpha_trace_dir / "blueprint.json")


def run(config_path: str | Path | None = None, *, stage: str = "full") -> dict[str, object]:
    if stage not in {"surfaces", "pca", "full"}:
        raise ValueError("stage must be surfaces, pca or full")
    config = load_config(config_path)
    run_dir = ensure_run_directories(config)

    option_panel, spot_series = load_option_panel(config)
    pd.DataFrame(option_panel.attrs.get("forward_diagnostics", [])).to_csv(run_dir / "forward_diagnostics.csv", index=False)
    _write_json(option_panel.attrs.get("quote_diagnostics", {}), run_dir / "quote_diagnostics.json")
    option_panel.attrs.clear()
    if option_panel.empty:
        raise ValueError("No quotes passed forward estimation and OTM price filters; inspect quote diagnostics.")
    option_panel.to_csv(run_dir / "cleaned_panel.csv", index=False)

    if config.calibration.calibration_method == "ssvi":
        calibrations = _calibrate_ssvi_panel(config, option_panel)
    else:
        calibrations = _calibrate_svi_panel(config, option_panel)
    calibrations.to_csv(run_dir / "calibration_table.csv", index=False)

    smile_checks, calendar_checks, no_arb_summary = _evaluate_no_arb(calibrations, config.grid.log_moneyness)
    smile_checks.to_csv(run_dir / "no_arb_smile_checks.csv", index=False)
    calendar_checks.to_csv(run_dir / "no_arb_calendar_checks.csv", index=False)
    _write_json(no_arb_summary, run_dir / "no_arb_summary.json")

    summary = {
        "run_name": config.run_name,
        "data_mode": config.data_mode,
        "underlier": config.market.underlier,
        "stage": stage,
        "n_option_rows": int(len(option_panel)),
        "n_surface_dates": int(calibrations["date"].nunique()),
        "n_calibrated_smiles": int(len(calibrations)),
        "no_arb": no_arb_summary,
        "results_dir": str(run_dir),
    }
    if stage == "surfaces":
        _write_json(summary, run_dir / "surfaces_summary.json")
        print(json.dumps(summary))
        return summary

    surface_pca = SurfacePCA(
        tenors_days=config.grid.tenors_days,
        log_moneyness=config.grid.log_moneyness,
        n_components=config.forecast.n_pcs,
    )
    surfaces = surface_pca.build_surface_frame(calibrations)
    surfaces.to_csv(run_dir / "surface_grid.csv")
    scores = surface_pca.fit(surfaces)
    scores.to_csv(run_dir / "pca_scores.csv")
    surface_pca.loadings().to_csv(run_dir / "pca_loadings.csv")

    synthetic = config.data_mode == "synthetic_fixture"
    _plot_explained_variance(surface_pca, run_dir / "pca_explained_variance.png", synthetic=synthetic)
    summary["pca_explained_variance_ratio"] = [float(value) for value in surface_pca.explained_variance_ratio()]
    if stage == "pca":
        _write_json(summary, run_dir / "pca_summary.json")
        print(json.dumps(summary))
        return summary

    forecast_metrics, varswap_proxy, best_model = _forecast_models(config, surfaces, surface_pca, scores, spot_series)
    forecast_metrics.to_csv(run_dir / "forecast_metrics.csv", index=False)
    varswap_proxy.to_csv(run_dir / "variance_swap_proxy.csv", index=False)

    _plot_varswap_proxy(varswap_proxy, run_dir / "variance_swap_proxy.png", synthetic=synthetic)

    summary = {
        **summary,
        "n_surface_dates": int(len(surfaces)),
        "n_calibrated_smiles": int(len(calibrations)),
        "no_arb": no_arb_summary,
        "pca_explained_variance_ratio": [float(value) for value in surface_pca.explained_variance_ratio()],
        "best_model": best_model,
        "best_model_surface_rmse": float(forecast_metrics.loc[forecast_metrics["model"] == best_model, "surface_rmse"].iloc[0]),
        "best_model_factor_directional_accuracy": float(
            forecast_metrics.loc[forecast_metrics["model"] == best_model, "factor_directional_accuracy"].iloc[0]
        ),
        "best_model_varswap_sharpe": float(forecast_metrics.loc[forecast_metrics["model"] == best_model, "varswap_sharpe"].iloc[0]),
        "results_dir": str(run_dir),
    }
    _write_json(summary, run_dir / "summary.json")
    _write_alpha_trace(config, summary)

    print(
        "P3 complete | "
        f"mode={config.data_mode} | smiles={len(calibrations)} | "
        f"best_model={best_model} | surface_rmse={summary['best_model_surface_rmse']:.6f}"
    )
    return summary


def main(config_path: str | Path | None = None, *, stage: str = "full") -> dict[str, object]:
    return run(config_path, stage=stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--stage", choices=["surfaces", "pca", "full"], default="full")
    args = parser.parse_args()
    main(args.config, stage=args.stage)
