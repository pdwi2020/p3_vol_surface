"""Local option-calibration and PCA diagnostics; historical studies are separate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from p3.config import P3Config, ensure_run_directories, load_config  # noqa: E402
from p3.data_loader import load_option_panel  # noqa: E402
from p3.evaluation import no_arb_pass_rates  # noqa: E402
from p3.no_arb_checks import butterfly_check, calendar_check  # noqa: E402
from p3.ssvi import fit_ssvi_surface, ssvi_to_raw_svi_slice  # noqa: E402
from p3.surface_pca import SurfacePCA  # noqa: E402
from p3.svi_calibration import SVICalibrator, svi_total_variance  # noqa: E402


def _write_json(payload, path):
    path.write_text(json.dumps(payload, indent=2, default=str))


def _evaluate_no_arb(calibration_df, log_moneyness_grid):
    dense_grid = np.linspace(min(-2., min(log_moneyness_grid)), max(2., max(log_moneyness_grid)), 801)
    smiles = []
    for _, row in calibration_df.iterrows():
        smiles.append({"date": pd.Timestamp(row.date), "expiration": pd.Timestamp(row.expiration),
                       "dte": int(row.dte), "fit_rmse": float(row.fit_rmse),
                       **butterfly_check(row, forward=float(row.forward), ttm=float(row.ttm), k_grid=dense_grid)})
    smile_checks = pd.DataFrame(smiles).sort_values(["date", "expiration"]).reset_index(drop=True)
    calendar_checks = pd.DataFrame([{"date": pd.Timestamp(date), **calendar_check(frame, k_grid=dense_grid)}
                                    for date, frame in calibration_df.groupby("date", sort=True)])
    return smile_checks, calendar_checks, no_arb_pass_rates(smile_checks, calendar_checks)


def _calibrate_svi_panel(config: P3Config, option_panel):
    calibrator = SVICalibrator(bounds=config.calibration.bounds, optimizer=config.calibration.optimizer,
                               min_quotes_per_smile=config.calibration.min_quotes_per_smile,
                               maxiter=config.calibration.maxiter, weighting=config.calibration.weighting,
                               spread_floor=config.calibration.spread_floor)
    return calibrator.fit(option_panel)


def _calibrate_ssvi_panel(config: P3Config, option_panel):
    rows = []
    for date, panel in option_panel.groupby("date", sort=True):
        fit = fit_ssvi_surface(panel, phi_form=config.calibration.phi_form,
                               init_params=config.calibration.ssvi_init_params.model_dump(by_alias=True),
                               bounds=config.calibration.bounds, optimizer=config.calibration.optimizer,
                               min_quotes_per_smile=config.calibration.min_quotes_per_smile,
                               maxiter=config.calibration.maxiter, weighting=config.calibration.weighting,
                               spread_floor=config.calibration.spread_floor)
        for expiration, frame in panel.groupby("expiration", sort=True):
            smile = frame.sort_values("log_moneyness").drop_duplicates("log_moneyness")
            ttm = float(smile.ttm.iloc[0])
            params = ssvi_to_raw_svi_slice(ttm, fit.params)
            target = smile.implied_vol.to_numpy()**2 * ttm
            fitted = svi_total_variance(smile.log_moneyness.to_numpy(), params)
            rows.append({"date": pd.Timestamp(date), "expiration": pd.Timestamp(expiration),
                         "dte": int(smile.dte.iloc[0]), "ttm": ttm, "spot": float(smile.spot.iloc[0]),
                         "forward": float(smile.forward.iloc[0]),
                         "discount_factor": float(smile.discount_factor.iloc[0]),
                         "weighting": config.calibration.weighting, "quote_count": len(smile),
                         "fit_success": fit.success, "fit_rmse": float(np.sqrt(np.mean((fitted - target)**2))),
                         "objective": fit.objective, "iterations": fit.iterations,
                         "ssvi_theta": float(fit.params.theta_t[ttm]), "ssvi_rho": float(fit.params.rho),
                         "ssvi_phi_form": fit.params.phi_form,
                         **{f"ssvi_{name}": float(value) for name, value in fit.params.phi_params.items()}, **params})
    if not rows:
        raise ValueError("No SSVI surfaces were calibrated.")
    return pd.DataFrame(rows).sort_values(["date", "expiration"]).reset_index(drop=True)


def _plot_explained_variance(pca, path, *, synthetic=False):
    fig, ax = plt.subplots(figsize=(7, 4))
    ratios = pca.explained_variance_ratio()
    ax.bar([f"PC{i + 1}" for i in range(len(ratios))], ratios)
    ax.set_ylabel("Explained variance ratio")
    ax.set_title("Synthetic test: total-variance PCA" if synthetic else "Local total-variance PCA diagnostic")
    fig.tight_layout()
    fig.savefig(path, dpi=150, metadata={"Software": "P3"})
    plt.close(fig)


def run(config_path: str | Path | None = None, *, stage="pca"):
    if stage not in {"surfaces", "pca"}:
        raise ValueError("stage must be surfaces or pca")
    config = load_config(config_path)
    output = ensure_run_directories(config)
    panel, _ = load_option_panel(config)
    pd.DataFrame(panel.attrs.get("forward_diagnostics", [])).to_csv(output / "forward_diagnostics.csv", index=False)
    _write_json(panel.attrs.get("quote_diagnostics", {}), output / "quote_diagnostics.json")
    panel.attrs.clear()
    if panel.empty:
        raise ValueError("No quotes passed forward estimation and OTM price filters.")
    panel.to_csv(output / "cleaned_panel.csv", index=False)
    calibrations = _calibrate_ssvi_panel(config, panel) if config.calibration.calibration_method == "ssvi" else (
        _calibrate_svi_panel(config, panel))
    calibrations.to_csv(output / "calibration_table.csv", index=False)
    smiles, calendars, no_arb = _evaluate_no_arb(calibrations, config.grid.log_moneyness)
    smiles.to_csv(output / "no_arb_smile_checks.csv", index=False)
    calendars.to_csv(output / "no_arb_calendar_checks.csv", index=False)
    _write_json(no_arb, output / "no_arb_summary.json")
    summary = {"run_name": config.run_name, "data_mode": config.data_mode, "underlier": config.market.underlier,
               "stage": stage, "n_option_rows": len(panel), "n_surface_dates": int(calibrations.date.nunique()),
               "n_calibrated_smiles": len(calibrations), "no_arb": no_arb, "results_dir": str(output)}
    if stage == "pca":
        pca = SurfacePCA(tenors_days=config.grid.tenors_days, log_moneyness=config.grid.log_moneyness,
                         n_components=config.forecast.n_pcs)
        surfaces = pca.build_surface_frame(calibrations)
        surfaces.to_csv(output / "surface_grid.csv")
        pca.fit(surfaces).to_csv(output / "pca_scores.csv")
        pca.loadings().to_csv(output / "pca_loadings.csv")
        _plot_explained_variance(pca, output / "pca_explained_variance.png", synthetic=config.data_mode == "synthetic_fixture")
        summary["pca_explained_variance_ratio"] = pca.explained_variance_ratio().tolist()
    _write_json(summary, output / f"{stage}_summary.json")
    print(json.dumps(summary))
    return summary


def main(config_path=None, *, stage="pca"):
    return run(config_path, stage=stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--stage", choices=["surfaces", "pca"], default="pca")
    args = parser.parse_args()
    main(args.config, stage=args.stage)
