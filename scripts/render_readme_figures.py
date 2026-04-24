#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "readme_figures"
CACHE_DIR = Path(tempfile.gettempdir()) / "p3_readme_figures_matplotlib"
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR / "cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter


def svi_total_variance(log_moneyness: float, params: dict[str, float]) -> float:
    shifted = log_moneyness - params["m"]
    return params["a"] + params["b"] * (params["rho"] * shifted + math.sqrt(shifted * shifted + params["sigma"] * params["sigma"]))


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


PREFERRED_SLICES = (
    ("default_fixture_mvp", "2024-01-02", "2024-01-23"),
    ("fixture_ssvi", "2024-01-02", "2024-01-23"),
)


def _choose_calibration_row(calibrations: list[dict[str, str]], run_name: str) -> dict[str, str] | None:
    for preferred_run, preferred_date, preferred_expiration in PREFERRED_SLICES:
        if run_name != preferred_run:
            continue
        for row in calibrations:
            if row["date"] == preferred_date and row["expiration"] == preferred_expiration:
                return row
    if not calibrations:
        return None
    return min(
        calibrations,
        key=lambda row: (row["date"], int(float(row["dte"])), row["expiration"]),
    )


def find_saved_slice() -> dict[str, object] | None:
    preferred_runs = ("default_fixture_mvp", "fixture_ssvi", "real_snapshot_mvp")
    for run_name in preferred_runs:
        panel_path = ROOT / "results" / run_name / "cleaned_panel.csv"
        calibration_path = ROOT / "results" / run_name / "calibration_table.csv"
        if not panel_path.exists() or not calibration_path.exists():
            continue

        calibrations = [
            row
            for row in read_csv_rows(calibration_path)
            if row.get("fit_success", "").lower() == "true" and int(float(row.get("quote_count", "0") or 0)) >= 5
        ]
        chosen = _choose_calibration_row(calibrations, run_name)
        if chosen is None:
            continue

        by_strike: dict[float, dict[str, float]] = {}
        for row in read_csv_rows(panel_path):
            if row["date"] != chosen["date"] or row["expiration"] != chosen["expiration"]:
                continue
            key = round(float(row["strike"]), 8)
            bucket = by_strike.setdefault(key, {"strike_sum": 0.0, "k_sum": 0.0, "vol_sum": 0.0, "count": 0.0})
            bucket["strike_sum"] += float(row["strike"])
            bucket["k_sum"] += float(row["log_moneyness"])
            bucket["vol_sum"] += float(row["implied_vol"])
            bucket["count"] += 1.0

        if len(by_strike) < 5:
            continue

        points = []
        for _, bucket in sorted(by_strike.items()):
            count = bucket["count"]
            points.append(
                {
                    "log_moneyness": bucket["k_sum"] / count,
                    "strike": bucket["strike_sum"] / count,
                    "implied_vol": bucket["vol_sum"] / count,
                }
            )

        return {
            "source": f"{run_name} fixture slice",
            "date": chosen["date"],
            "expiration": chosen["expiration"],
            "dte": int(float(chosen["dte"])),
            "ttm": float(chosen["ttm"]),
            "spot": float(chosen["spot"]),
            "forward": float(chosen["forward"]),
            "params": {name: float(chosen[name]) for name in ("a", "b", "rho", "m", "sigma")},
            "points": points,
        }
    return None


def synthetic_slice() -> dict[str, object]:
    spot = 100.0
    forward = 100.0
    ttm = 1.0
    params = {"a": 0.04, "b": 0.10, "rho": -0.60, "m": 0.0, "sigma": 0.20}
    points = []
    for ratio in (0.8, 0.9, 1.0, 1.1, 1.2):
        strike = ratio * spot
        log_moneyness = math.log(strike / forward)
        total_variance = svi_total_variance(log_moneyness, params)
        points.append(
            {
                "log_moneyness": log_moneyness,
                "strike": strike,
                "implied_vol": math.sqrt(max(total_variance / ttm, 1e-12)),
            }
        )
    return {
        "source": "synthetic fallback slice",
        "date": "synthetic",
        "expiration": "synthetic",
        "dte": 252,
        "ttm": ttm,
        "spot": spot,
        "forward": forward,
        "params": params,
        "points": points,
    }


def ratio_grid(min_k: float, max_k: float, spot: float, forward: float, steps: int = 201) -> list[float]:
    if steps < 2:
        return [(forward / spot) * math.exp(min_k)]
    return [
        (forward / spot) * math.exp(min_k + (max_k - min_k) * idx / (steps - 1))
        for idx in range(steps)
    ]


def render_svi_smile(out_path: Path) -> None:
    payload = find_saved_slice() or synthetic_slice()
    params = payload["params"]
    ttm = float(payload["ttm"])
    spot = float(payload["spot"])
    forward = float(payload["forward"])
    points = payload["points"]

    market_x = [point["strike"] / spot for point in points]
    market_y = [point["implied_vol"] for point in points]
    min_k = min(point["log_moneyness"] for point in points)
    max_k = max(point["log_moneyness"] for point in points)
    fit_x = ratio_grid(min_k, max_k, spot, forward)
    fit_y = []
    for ratio in fit_x:
        strike = ratio * spot
        log_moneyness = math.log(strike / forward)
        total_variance = svi_total_variance(log_moneyness, params)
        fit_y.append(math.sqrt(max(total_variance / ttm, 1e-12)))

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ax.plot(fit_x, fit_y, color="#124559", linewidth=2.4, label="SVI fit")
    ax.scatter(market_x, market_y, color="#d95d39", marker="x", s=85, linewidths=2.0, label="Market slice")
    ax.set_title("Example SVI smile fit")
    ax.set_xlabel("Strike / spot")
    ax.set_ylabel("Implied volatility")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(alpha=0.25, linewidth=0.8)
    ax.legend(frameon=False, loc="upper right")

    param_text = (
        f"source: {payload['source']}\n"
        f"date: {payload['date']}  expiry: {payload['expiration']}  dte: {payload['dte']}\n"
        f"a={params['a']:.4f}, b={params['b']:.4f}, rho={params['rho']:.3f}, "
        f"m={params['m']:.3f}, sigma={params['sigma']:.3f}"
    )
    ax.text(
        0.02,
        0.03,
        param_text,
        transform=ax.transAxes,
        fontsize=9,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.9, "edgecolor": "#d0d7de"},
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def parse_summary_from_json(path: Path) -> dict[int, dict[str, dict[str, float]]] | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    return {int(horizon): models for horizon, models in raw.items()}


def parse_summary_from_memo(path: Path) -> dict[int, dict[str, dict[str, float]]] | None:
    if not path.exists():
        return None
    summary: dict[int, dict[str, dict[str, float]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        parts = [part.strip() for part in stripped.strip("|").split("|")]
        if len(parts) != 5 or parts[0] in {"Horizon", "---"}:
            continue
        try:
            horizon = int(parts[0])
            model = parts[1]
            mse = float(parts[2])
            qlike = float(parts[3])
            n_observations = int(parts[4])
        except ValueError:
            continue
        summary.setdefault(horizon, {})[model] = {
            "mse": mse,
            "qlike": qlike,
            "n_observations": n_observations,
        }
    return summary or None


def load_horserace_summary() -> dict[int, dict[str, dict[str, float]]]:
    summary = parse_summary_from_json(ROOT / "results" / "forecast_horserace" / "summary.json")
    if summary is not None:
        return summary
    summary = parse_summary_from_memo(ROOT / "memo.md")
    if summary is not None:
        return summary
    raise FileNotFoundError("No horserace summary found in results/forecast_horserace/summary.json or memo.md.")


def render_horserace_losses(out_path: Path) -> None:
    summary = load_horserace_summary()
    horizons = sorted(summary)
    labels = [f"h={horizon}" for horizon in horizons]
    x_positions = list(range(len(horizons)))
    width = 0.34

    colors = {"HAR": "#f4a261", "GARCH": "#2a9d8f"}
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))

    for axis, metric, title in (
        (axes[0], "mse", "MSE loss"),
        (axes[1], "qlike", "QLIKE loss"),
    ):
        har_values = [summary[h]["HAR"][metric] for h in horizons]
        garch_values = [summary[h]["GARCH"][metric] for h in horizons]
        har_pos = [value - width / 2 for value in x_positions]
        garch_pos = [value + width / 2 for value in x_positions]
        axis.bar(har_pos, har_values, width=width, color=colors["HAR"], label="HAR-RV")
        axis.bar(garch_pos, garch_values, width=width, color=colors["GARCH"], label="GARCH(1,1)")
        axis.set_xticks(x_positions, labels)
        axis.set_title(title)
        axis.set_xlabel("Forecast horizon")
        axis.grid(axis="y", alpha=0.25, linewidth=0.8)

    axes[0].set_ylabel("Loss")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1e}"))
    axes[1].set_ylabel("Loss")
    axes[1].axhline(0.0, color="#7d8590", linewidth=0.8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    fig.text(
        0.5,
        0.01,
        "Lower is better. GARCH wins h=1 and h=22; h=5 is effectively a split decision.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svi_path = OUT_DIR / "svi_smile_fit.png"
    horserace_path = OUT_DIR / "har_vs_garch_losses.png"
    render_svi_smile(svi_path)
    render_horserace_losses(horserace_path)
    print(f"wrote {svi_path.relative_to(ROOT)}")
    print(f"wrote {horserace_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
