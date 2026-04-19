from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

_CACHE_DIR = Path("results/forecast_horserace")
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_DIR / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_DIR))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from p3.forecast_horserace import daily_rv_proxy_from_spot, summarize_horserace, walk_forward_horserace


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the HAR-RV vs GARCH(1,1) realized-vol horserace.")
    parser.add_argument("--spot-csv", default="/Volumes/Crucial X9/data/market_data/p3/spy/spot_history.csv")
    parser.add_argument("--out-dir", default="results/forecast_horserace")
    parser.add_argument("--initial-window", type=int, default=60)
    parser.add_argument("--horizons", default="1,5,22")
    return parser.parse_args()


def flatten_summary(summary: dict) -> pd.DataFrame:
    rows = []
    for horizon, models in summary.items():
        for model, metrics in models.items():
            rows.append({"horizon": int(horizon), "model": model, **metrics})
    return pd.DataFrame(rows).sort_values(["horizon", "model"]).reset_index(drop=True)


def plot_metrics(summary_frame: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(summary_frame["horizon"].nunique())
    width = 0.35
    for axis, metric, title in zip(axes, ("qlike", "mse"), ("QLIKE", "MSE"), strict=True):
        pivot = summary_frame.pivot(index="horizon", columns="model", values=metric).reindex(columns=["HAR", "GARCH"])
        axis.bar(x - width / 2, pivot["HAR"].to_numpy(), width=width, label="HAR")
        axis.bar(x + width / 2, pivot["GARCH"].to_numpy(), width=width, label="GARCH")
        axis.set_xticks(x, pivot.index.to_list())
        axis.set_title(title)
        axis.set_xlabel("Horizon")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    horizons = tuple(int(part) for part in args.horizons.split(",") if part.strip())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spot = pd.read_csv(args.spot_csv, parse_dates=["date"]).set_index("date")["spot"].astype(float).sort_index()
    returns = np.log(spot).diff().dropna().rename("log_return")
    rv = daily_rv_proxy_from_spot(spot)
    panel = walk_forward_horserace(rv, returns, horizons=horizons, initial_window=args.initial_window)
    summary = summarize_horserace(panel)
    summary_frame = flatten_summary(summary)

    panel.to_csv(out_dir / "horserace_results.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_metrics(summary_frame, out_dir / "qlike_mse.png")

    print("HAR-RV vs GARCH(1,1) HORSERACE")
    print(f"data: SPY daily spot, n={len(spot)} days, {spot.index.min().date()} to {spot.index.max().date()}")
    print(f"walk-forward: initial_window={args.initial_window}, horizons={horizons}\n")
    print(f"{'Horizon':<8} {'Model':<6} {'MSE':>12} {'QLIKE':>10} {'n_obs':>6}")
    for row in summary_frame.itertuples(index=False):
        print(f"{row.horizon:<8} {row.model:<6} {row.mse:>12.4e} {row.qlike:>10.4f} {row.n_observations:>6}")


if __name__ == "__main__":
    main()
