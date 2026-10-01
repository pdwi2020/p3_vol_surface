"""Reproducible research figures from the published numerical tables."""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from p3.config import load_config  # noqa: E402

FIGURES = ("surface_pca.png", "implied_vrp.png", "forecast_losses.png", "roughness_pricing.png")
TABLES = ("surfaces_summary.csv", "pca.csv", "implied_var_vs_vix.csv", "vrp.csv", "horserace.csv", "roughness.csv")


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight", metadata={"Software": "P3"})
    plt.close(fig)


def render_figures(config):
    root = config.paths.results_dir / "published"
    # Read every required table before making or replacing any figure.
    tables = {name: pd.read_csv(root / name) for name in TABLES}
    output = root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    surface, pca = tables[TABLES[0]], tables[TABLES[1]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fits = surface.loc[surface.period.eq("all") & surface.scope.eq("slice")]
    for model, group in fits.groupby("model", sort=True):
        axes[0].plot(group.dte_bucket, group.iv_rmse_vol_points, marker="o", label=model.upper())
    axes[0].set(title="Price-derived smile fits", xlabel="DTE bucket", ylabel="IV RMSE (vol points)")
    axes[0].legend(frameon=False)
    shares = pca.loc[pca.scope.eq("loading")].drop_duplicates(["period", "component"])
    periods = pca.loc[pca.scope.eq("sample"), "period"].tolist()
    for j, component in enumerate((1, 2, 3)):
        selected = shares.loc[shares.component.eq(component)].set_index("period").variance_share.reindex(periods)
        axes[1].bar(np.arange(len(periods)) + (j - 1) * .23, 100 * selected, .23, label=f"PC{component}")
    axes[1].set(xticks=np.arange(len(periods)), xticklabels=periods, title="Consecutive-session IV changes",
                ylabel="Explained variance (%)")
    axes[1].tick_params(axis="x", labelrotation=15)
    axes[1].legend(frameon=False)
    _save(fig, output / FIGURES[0])

    implied, vrp = tables[TABLES[2]], tables[TABLES[3]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    coverage = implied.loc[implied.kind.eq("comparison") & implied.variant.eq("observed") & implied.period.ne("full")]
    axes[0].bar(coverage.period.astype(str), coverage.available, color="#217a8a")
    axes[0].set(title="Observed SPY 30-day strip coverage", xlabel="Year", ylabel="Available session count")
    distribution = vrp.loc[vrp.kind.eq("vrp_distribution") & vrp.scope.eq("individual")
                            & vrp.implied_source.eq("VIX") & vrp.period.ne("full")]
    for measure, part in distribution.groupby("realized_measure", sort=True):
        axes[1].plot(part.period.astype(str), part.vrp_mean, marker="o", label=measure.replace("_", " "))
    axes[1].axhline(0, color="grey", lw=.8)
    axes[1].set(title="Ex-post VIX minus future RV", xlabel="Year", ylabel="Mean annual variance spread")
    axes[1].tick_params(axis="x", labelrotation=35)
    axes[1].legend(frameon=False, fontsize=8)
    _save(fig, output / FIGURES[1])

    forecasts = tables[TABLES[4]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    common = forecasts.loc[forecasts.kind.eq("common_loss") & forecasts.group.eq("primary_four_model")]
    colours = {model: f"C{index}" for index, model in enumerate(sorted(common.model.unique()))}
    # Both panels read off the insanity-filtered rule. Under the preregistered
    # 1e-12 floor two models leave the QLIKE axis entirely, which a shared scale
    # can only show by compressing every informative difference into one line,
    # so those values are named instead of plotted.
    for axis, loss in zip(axes, ("mse", "qlike"), strict=True):
        selected = common.loc[common.loss.eq(loss) & common.forecast_variant.eq("filtered")]
        for model, part in selected.groupby("model", sort=True):
            part = part.sort_values("horizon")
            axis.plot(part.horizon, part.mean_loss, marker="o", color=colours[model], label=model)
        axis.set(title=f"Common-date {loss.upper()}", xlabel="Horizon (sessions)", ylabel="Mean loss",
                 xticks=[1, 5, 22])
        if len(selected):
            axis.legend(frameon=False, fontsize=8)
    axes[0].set_yscale("log")
    floored = common.loc[common.loss.eq("qlike") & common.forecast_variant.eq("floored")]
    off_scale = floored.loc[floored.mean_loss > 0].sort_values(["horizon", "model"])
    note = "insanity-filtered rule; under the 1e-12 floor " + ", ".join(
        f"{row.model} h={row.horizon:.0f} is {row.mean_loss:.3g}" for row in off_scale.itertuples())
    # Reserve room below the lowest series so the note cannot cover a marker.
    axes[1].margins(y=.30)
    axes[1].text(.02, .02, note if len(off_scale) else "insanity-filtered rule",
                 transform=axes[1].transAxes, fontsize=7, wrap=True)
    _save(fig, output / FIGURES[2])

    roughness = tables[TABLES[5]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    estimates = roughness.loc[roughness.kind.eq("roughness_estimate")]
    # Intervals need not contain the point estimate; draw endpoints directly.
    axes[0].vlines(estimates.q, estimates.ci_lower, estimates.ci_upper, color="#217a8a", lw=2)
    axes[0].scatter(estimates.q, estimates.h, color="#c25a3c", zorder=3)
    axes[0].set(title="Log-volatility moment scaling", xlabel="Moment order q", ylabel="H and 95% percentile interval")
    smile = roughness.loc[roughness.kind.eq("pricing_strike")]
    if len(smile):
        smile = smile.sort_values("log_moneyness")
        axes[1].plot(smile.log_moneyness, 100 * smile.market_iv, marker="o", label="Observed price-derived IV")
        axes[1].plot(smile.log_moneyness, 100 * smile.model_iv, marker="o", label="Independent-seed prototype")
        axes[1].fill_between(smile.log_moneyness, 100 * smile.iv_ci_lower, 100 * smile.iv_ci_upper,
                             alpha=.2, label="95% Monte Carlo price interval in IV")
        axes[1].legend(frameon=False, fontsize=8)
    else:
        status = roughness.loc[roughness.kind.eq("pricing_status"), "status"]
        axes[1].text(.5, .5, status.iloc[-1] if len(status) else "pricing_unavailable", ha="center")
    axes[1].set(title="One descriptive historical smile", xlabel="log(K/F)", ylabel="IV (vol points)")
    _save(fig, output / FIGURES[3])
    return {"status": "complete", "figures": list(FIGURES)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    print(json.dumps(render_figures(load_config(args.config))))


if __name__ == "__main__":
    main()
