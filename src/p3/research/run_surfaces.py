"""Resumable historical surface study from verified filtered caches."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from p3.config import load_config
from p3.data.build import fingerprint
from p3.data.rates import DISCOUNT_SOURCE
from p3.data.storage import DailyParquet, atomic_path, write_frame, write_json
from p3.research.alignment import xnys_sessions
from p3.research.surface_pca import surface_pca_study
from p3.research.surfaces import BOUNDS, CHECK_GRID, GRID_COLUMNS, K_GRID, TENORS, fit_surface_day, summarize_surfaces


def _numeric_json(value):
    if isinstance(value, dict):
        return {str(key): _numeric_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_numeric_json(item) for item in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(_numeric_json(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def _dependencies() -> dict:
    root = Path(__file__).parents[1]
    modules = (
        "research/run_surfaces.py",
        "research/surfaces.py",
        "research/surface_pca.py",
        "research/alignment.py",
        "data/storage.py",
        "data/build.py",
        "config.py",
        "svi_calibration.py",
        "ssvi.py",
        "no_arb_checks.py",
        "implied_vol.py",
    )
    return {
        "code": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in modules},
        "versions": {
            name: version(name)
            for name in (
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "pyarrow",
                "pydantic",
                "exchange-calendars",
                "threadpoolctl",
            )
        },
        "python": platform.python_version(),
        "settings": {
            "bounds": BOUNDS,
            "min_quotes": 7,
            "min_expiries": 5,
            "maxiter": 200,
            "optimizer": "SLSQP",
            "weighting": "vega",
            "phi_form": "power_law",
            "initial": {"rho": -0.4, "eta": 0.8, "gamma": 0.25},
            "k_grid": K_GRID.tolist(),
            "tenors": TENORS,
            "check_grid_points": len(CHECK_GRID),
            "threads": 1,
        },
    }


def _input_key(cache: Path, year: int, dependencies: dict, rates_file: Path) -> dict:
    filtered = cache / "filtered" / "kaggle_iv" / f"{year}.parquet"
    canonical = cache / "kaggle_iv" / f"{year}.parquet"
    manifest = filtered.with_suffix(".manifest.json")
    saved = json.loads(manifest.read_text())
    expected = {
        "filters": {"max_relative_spread": 0.5, "min_dte": 7, "max_dte": 730, "vega_floor": 1e-6},
        "min_quotes": 7,
        "discount_source": DISCOUNT_SOURCE,
    }
    if saved["output"] != fingerprint(filtered) or saved["key"]["settings"] != expected:
        raise ValueError("Filtered cache is stale or uses unregistered quote settings.")
    root = Path(__file__).parents[1]
    source_modules = ("data/storage.py", "data/quality.py", "data/rates.py", "data_loader.py",
                      "forward.py", "implied_vol.py")
    current_code = {Path(name).name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in source_modules}
    if saved["key"]["code"] != current_code:
        raise ValueError("Filtered cache code fingerprint is stale; rebuild the data layer.")
    recorded = {record["name"]: record for record in saved["key"]["inputs"]}
    if canonical.name not in recorded or rates_file.name not in recorded:
        raise ValueError("Filtered cache does not record its option and rate inputs; rebuild the data layer.")
    for name, record in recorded.items():
        source = rates_file if name == rates_file.name else cache / "kaggle_iv" / name
        if fingerprint(source) != record:
            raise ValueError("Filtered cache source fingerprint is stale; rebuild the data layer.")
    return _numeric_json(
        {
            "schema": 1,
            "dependencies": dependencies,
            "filtered": fingerprint(filtered),
            "canonical": fingerprint(canonical),
            "filter_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        }
    )


def _day_checkpoint(path: Path, key: dict, date: pd.Timestamp, build) -> tuple[dict, bool, float]:
    if path.exists():
        try:
            saved = json.loads(path.read_text())
            if (
                saved["key"] == key
                and saved["report"]["date"] == date.date().isoformat()
                and saved["report_sha256"] == _digest(saved["report"])
            ):
                return saved["report"], True, saved["seconds"]
        except (ValueError, KeyError, TypeError):
            pass
    started = time.monotonic()
    report = _numeric_json(build())
    elapsed = time.monotonic() - started
    write_json({"key": key, "report": report, "report_sha256": _digest(report), "seconds": elapsed}, path)
    return report, False, elapsed


def run_surface_study(config, *, start="2019-01-01", end="2024-12-31", limit=None, publish=False) -> dict:
    """Run one day at a time and publish only an untruncated registered sample."""
    if pd.Timestamp(start) < pd.Timestamp("2019-01-01") or pd.Timestamp(end) > pd.Timestamp("2024-12-31"):
        raise ValueError("Requested dates must lie within the registered surface sample.")
    sessions = xnys_sessions(start, end)
    if not len(sessions) or (limit is not None and limit < 1):
        raise ValueError("Use a nonempty session interval and a positive optional limit.")
    full_sample = start == "2019-01-01" and end == "2024-12-31" and limit is None
    if publish and not full_sample:
        raise ValueError("Partial or benchmark runs cannot publish the historical headline tables.")
    cache = config.paths.cache_dir.resolve()
    for source in (config.paths.data_dir, config.paths.lake_dir):
        if source is not None:
            source = source.resolve()
            if cache == source or cache.is_relative_to(source) or source.is_relative_to(cache):
                raise ValueError("Research caches must be separate from input directories.")
    selected = sessions[:limit] if limit is not None else sessions
    base = cache / "research" / "surfaces"
    base.mkdir(parents=True, exist_ok=True)
    with (base / "run.lock").open("a") as lock, threadpool_limits(limits=1):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A surface study is already running in this cache.") from error
        started = time.monotonic()
        dependencies = _dependencies()
        years = sorted(set(selected.year))
        keys = {year: _input_key(cache, year, dependencies, config.rates_file()) for year in years}
        reader = DailyParquet([cache / "filtered" / "kaggle_iv" / f"{year}.parquet" for year in years])
        canonical = DailyParquet([cache / "kaggle_iv" / f"{year}.parquet" for year in years])
        source_dates = set(canonical.dates)
        source_non_sessions = sorted(
            date for date in source_dates if selected[0] <= date <= selected[-1] and date not in sessions
        )
        reports, fit_seconds, cached_count = [], [], 0
        for position, date in enumerate(selected):
            key = keys[date.year]
            destination = base / "checkpoints" / _digest(key) / f"{date.date().isoformat()}.json"

            def build_day(current=date):
                panel = reader.read(current) if current in reader.groups else pd.DataFrame()
                report = fit_surface_day(panel, current)
                report["source_present"] = current in source_dates
                if current not in source_dates:
                    report["surface_status"] = "source_missing"
                return report

            report, cached, seconds = _day_checkpoint(destination, key, date, build_day)
            reports.append(report)
            fit_seconds.append(seconds)
            cached_count += int(cached)
            print(
                json.dumps(
                    {
                        "stage": "surfaces",
                        "date": report["date"],
                        "completed": position + 1,
                        "total": len(selected),
                        "cached": cached,
                        "seconds": round(seconds, 3),
                        "surface_status": report["surface_status"],
                        "grid_status": report["grid"]["status"],
                    }
                ),
                flush=True,
            )
        run_key = {"keys": keys, "dates": [date.date().isoformat() for date in selected], "full_sample": full_sample}
        destination = base / "runs" / _digest(run_key)
        grid = pd.DataFrame(np.nan, index=selected, columns=GRID_COLUMNS)
        for report in reports:
            if report["grid"]["status"] == "ok":
                grid.loc[pd.Timestamp(report["date"])] = report["grid"]["values"]
        summary = summarize_surfaces(reports)
        pca, pca_fits = surface_pca_study(grid)
        for model in ("svi", "ssvi"):
            frame = pd.DataFrame([row for report in reports for row in report[model]])
            write_frame(frame, destination / f"{model}_params.parquet")
        write_frame(grid.rename_axis("date").reset_index(), destination / "iv_grid.parquet")
        write_json(_numeric_json(pca_fits), destination / "pca_fits.json")
        for filename, frame in (("surfaces_summary.csv", summary), ("pca.csv", pca)):
            with atomic_path(destination / filename) as temporary:
                frame.to_csv(temporary, index=False)
            if publish:
                with atomic_path(config.paths.results_dir / "published" / filename) as temporary:
                    frame.to_csv(temporary, index=False)
        result = {
            "status": "complete" if full_sample else "partial",
            "sessions": len(selected),
            "cached_days": cached_count,
            "source_dates": sum(r["source_present"] for r in reports),
            "source_non_session_dates": [date.date().isoformat() for date in source_non_sessions],
            "converged_surfaces": sum(r["surface_status"] == "ok" for r in reports),
            "complete_grids": sum(r["grid"]["status"] == "ok" for r in reports),
            "grid_strike_extrapolated_fraction_mean": float(
                np.mean([r["grid"]["extrapolated_fraction"] for r in reports if r["grid"]["status"] == "ok"])
            )
            if any(r["grid"]["status"] == "ok" for r in reports)
            else None,
            "wall_seconds": time.monotonic() - started,
            "original_fit_seconds_sum": sum(fit_seconds),
            "mean_fit_seconds": float(np.mean(fit_seconds)),
            "max_fit_seconds": max(fit_seconds),
            "published": publish,
            "run_id": destination.name,
        }
        write_json({"key": _numeric_json(run_key), "result": result}, destination / "manifest.json")
        print(json.dumps(result), flush=True)
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--start", default="2019-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    run_surface_study(load_config(args.config), start=args.start, end=args.end, limit=args.limit, publish=args.publish)


if __name__ == "__main__":
    main()
