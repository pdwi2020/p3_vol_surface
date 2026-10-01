"""Single-threaded historical forecasts with per-origin recovery checkpoints."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from p3.config import load_config
from p3.data.build import fingerprint
from p3.data.storage import atomic_path, write_frame, write_json
from p3.research.alignment import xnys_sessions
from p3.research.forecast_study import (
    FORECAST_VARIANTS,
    GROUPS,
    HORIZONS,
    decode_forecasts,
    encode_forecasts,
    fit_regressions,
    forecast_comparison,
    forecast_summary,
    prepare_forecast_data,
    validate_forecasts,
)
from p3.research.forecasts import garch_forecasts
from p3.research.run_implied_variance import verified_vix
from p3.research.run_surfaces import _day_checkpoint, _digest, _numeric_json
from p3.research.run_vrp import verified_implied, verified_minute


def _dependencies():
    root = Path(__file__).parents[1]
    modules = ("research/run_forecasts.py", "research/forecast_study.py", "research/forecasts.py",
               "research/inference.py", "research/alignment.py", "research/run_vrp.py",
               "research/run_implied_variance.py", "research/run_surfaces.py", "garch.py",
               "data/storage.py", "data/build.py", "config.py")
    return {"code": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in modules},
            "versions": {name: version(name) for name in ("numpy", "pandas", "scipy", "arch", "pyarrow",
                                                          "exchange-calendars", "threadpoolctl")},
            "python": platform.python_version()}


def _read_day(path, key, date):
    try:
        saved = json.loads(path.read_text())
        if (saved["key"] == key and saved["report"]["date"] == date.date().isoformat()
                and saved["report_sha256"] == _digest(saved["report"])):
            return saved["report"], saved["seconds"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _comparison_checkpoint(path, key, build):
    try:
        saved = json.loads(path.read_text())
        if saved["key"] == key and saved["sha256"] == _digest(saved["report"]):
            return saved["report"], True
    except (OSError, ValueError, KeyError, TypeError):
        pass
    report = _numeric_json(build())
    write_json({"key": key, "report": report, "sha256": _digest(report)}, path)
    return report, False


def run_forecast_study(config, *, start="2010-01-01", end="2021-05-06", limit=None,
                       implied_run=None, publish=False):
    if pd.Timestamp(start) < pd.Timestamp("2010-01-01") or pd.Timestamp(end) > pd.Timestamp("2021-05-06"):
        raise ValueError("Requested origins must lie within the registered forecast sample.")
    sessions = xnys_sessions(start, end)
    if sessions.empty or (limit is not None and limit < 1):
        raise ValueError("Use a nonempty session interval and a positive optional limit.")
    full_sample = start == "2010-01-01" and end == "2021-05-06" and limit is None
    if publish and not full_sample:
        raise ValueError("Partial runs cannot publish the historical headline table.")
    selected = sessions[:limit] if limit is not None else sessions
    cache = config.paths.cache_dir.resolve()
    for source in (config.paths.data_dir, config.paths.lake_dir):
        if source is not None:
            source = source.resolve()
            if cache == source or cache.is_relative_to(source) or source.is_relative_to(cache):
                raise ValueError("Research caches must be separate from input directories.")
    base = cache / "research" / "forecasts"
    base.mkdir(parents=True, exist_ok=True)
    with (base / "run.lock").open("a") as lock, threadpool_limits(limits=1):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A forecast study is already running in this cache.") from error
        started = time.monotonic()
        minute, minute_key = verified_minute(config)
        vix, vix_key = verified_vix(config)
        implied, implied_key = verified_implied(config, vix_key, run_id=implied_run)
        data, excluded = prepare_forecast_data(minute, vix, implied)
        key = {"schema": 1, "dependencies": _dependencies(), "minute_manifest_sha256": minute_key,
               "vix_manifest_sha256": vix_key, "implied": implied_key,
               "settings": {"history_start": "2008-01-22", "history_end": "2021-05-06",
                            "horizons": list(HORIZONS), "minimum_training": 252,
                            "forecast_floor": 1e-12, "threads": 1}}
        checkpoint_dir = base / "checkpoints" / _digest(key)
        cached_reports = {date: saved for date in selected if (saved := _read_day(
            checkpoint_dir / f"{date.date().isoformat()}.json", key, date)) is not None}
        pending = selected[~selected.isin(cached_reports)]
        print(json.dumps({"stage": "regressions", "pending_origins": len(pending),
                          "cached_origins": len(cached_reports), "total_origins": len(selected)}), flush=True)
        regression_start = time.monotonic()
        regressions = fit_regressions(data, pending) if len(pending) else pd.DataFrame(columns=["date"])
        regression_rows = {date: encode_forecasts(part) for date, part in regressions.groupby("date")}
        regression_seconds = time.monotonic() - regression_start
        reports, seconds = [], []
        for position, date in enumerate(selected):
            path = checkpoint_dir / f"{date.date().isoformat()}.json"
            if date in cached_reports:
                report, elapsed = cached_reports[date]
                reused = True
            else:
                def build_day(current=date):
                    garch = garch_forecasts(data.returns, data.rv, HORIZONS,
                                           origins=pd.DatetimeIndex([current]), min_training=252)
                    return {"date": current.date().isoformat(),
                            "forecasts": [*regression_rows[current], *encode_forecasts(garch)]}

                report, reused, elapsed = _day_checkpoint(path, key, date, build_day)
            reports.append(report)
            seconds.append(elapsed)
            progress = {"stage": "forecasts", "date": report["date"], "completed": position + 1,
                        "total": len(selected), "cached": reused, "seconds": round(elapsed, 3),
                        "garch_status": next(r["status"] for r in report["forecasts"] if r["model"] == "GARCH"),
                        "elapsed_seconds": round(time.monotonic() - started, 2)}
            write_json(progress, base / "progress.json")
            print(json.dumps(progress), flush=True)
        forecasts = decode_forecasts([row for report in reports for row in report["forecasts"]])
        forecasts = forecasts.sort_values(["date", "model", "horizon"]).reset_index(drop=True)
        validate_forecasts(data, forecasts, selected)
        forecast_digest = _digest([report for report in reports])
        run_key = {"fit_key": _digest(key), "origins": selected.strftime("%Y-%m-%d").tolist(),
                   "forecast_sha256": forecast_digest, "full_sample": full_sample,
                   "groups": {name: list(models) for name, models in GROUPS.items()},
                   "inference": {"losses": ["mse", "qlike"], "mcs_reps": 1000, "seed": 1729,
                                 "mcs_size": 0.1, "mcs_method": "R", "bootstrap": "stationary",
                                 "forecast_variants": list(FORECAST_VARIANTS),
                                 "mcs_samples": ["common_origins", "contiguous_segment"]}}
        destination = base / "runs" / _digest(run_key)
        comparisons = []
        for group in GROUPS:
            for horizon in HORIZONS:
                for loss in ("mse", "qlike"):
                    for variant in FORECAST_VARIANTS:
                        report, reused = _comparison_checkpoint(
                            destination / "inference" / f"{group}-{horizon}-{loss}-{variant}.json", run_key,
                            lambda g=group, h=horizon, value=loss, v=variant: forecast_comparison(
                                data, forecasts, selected, g, h, value, variant=v))
                        comparisons.append((group, report))
                        print(json.dumps({"stage": "inference", "group": group, "horizon": horizon,
                                          "loss": loss, "variant": variant, "cached": reused,
                                          "n_common": report["n_common"],
                                          "mcs_status": report["mcs"]["status"],
                                          "mcs_n": report["mcs"]["n"]}), flush=True)
        summary = forecast_summary(forecasts, comparisons)
        write_frame(data.rename_axis("date").reset_index(), destination / "aligned_inputs.parquet")
        write_frame(forecasts, destination / "forecasts.parquet")
        write_frame(excluded, destination / "excluded_dates.parquet")
        with atomic_path(destination / "horserace.csv") as temporary:
            summary.to_csv(temporary, index=False)
        if publish:
            with atomic_path(config.paths.results_dir / "published" / "horserace.csv") as temporary:
                summary.to_csv(temporary, index=False)
        result = {"status": "complete" if full_sample else "partial", "origins": len(selected),
                  "cached_origins": len(cached_reports), "forecast_rows": len(forecasts),
                  "summary_rows": len(summary), "regression_seconds": regression_seconds,
                  "original_garch_seconds": sum(seconds), "wall_seconds": time.monotonic() - started,
                  "published": publish, "run_id": destination.name}
        files = ("aligned_inputs.parquet", "forecasts.parquet", "excluded_dates.parquet", "horserace.csv")
        write_json({"key": run_key, "fit_key": key, "result": result,
                    "outputs": {name: fingerprint(destination / name) for name in files}}, destination / "manifest.json")
        write_json({"stage": "complete", **result}, base / "progress.json")
        print(json.dumps(result), flush=True)
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default="2021-05-06")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--implied-run")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    run_forecast_study(load_config(args.config), start=args.start, end=args.end, limit=args.limit,
                       implied_run=args.implied_run, publish=args.publish)


if __name__ == "__main__":
    main()
