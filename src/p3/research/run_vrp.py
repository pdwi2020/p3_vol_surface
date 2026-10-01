"""Reproducible variance-premium study from verified daily caches."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import platform
import re
import time
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from p3.config import load_config
from p3.data.build import fingerprint
from p3.data.storage import atomic_path, write_frame, write_json
from p3.research.alignment import xnys_sessions
from p3.research.run_implied_variance import verified_forwards, verified_vix
from p3.research.run_surfaces import _dependencies, _digest, _input_key, _numeric_json
from p3.research.vrp import vrp_study


def verified_minute(config):
    path = config.paths.cache_dir / "minute_bars" / "daily.parquet"
    manifest_path = path.with_suffix(".manifest.json")
    saved = json.loads(manifest_path.read_text())
    root = Path(__file__).parents[1] / "data"
    code = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("storage.py", "minute_bars.py")}
    if (saved["output"] != fingerprint(path) or saved["key"]["code"] != code
            or saved["key"]["settings"] is not None or saved["key"]["inputs"] != [
                fingerprint(config.paths.data_dir / "real" / "spy_1min_2008_2021_cleaned.csv")]):
        raise ValueError("Minute cache fingerprint is stale; rebuild the data layer.")
    return pd.read_parquet(path, use_threads=False), hashlib.sha256(manifest_path.read_bytes()).hexdigest()


def _expected_implied_years(config):
    cache = config.paths.cache_dir
    dependencies = _dependencies()
    root = Path(__file__).parent
    code = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("implied_variance.py", "run_implied_variance.py")}
    return {str(year): {"schema": 1,
                       "surface_key": _digest(_input_key(cache, year, dependencies,
                                                         config.rates_file())),
                       "forwards": verified_forwards(cache, year)[1], "study_code": code,
                       "settings": {"target_dte": 30, "min_dte": 7, "max_dte": 60,
                                    "max_added_points": 2000, "threads": 1}}
            for year in range(2019, 2025)}


def verified_implied(config, vix_key, *, run_id=None):
    """Require an unchanged, complete study C output with current input keys."""
    if run_id is not None and re.fullmatch(r"[0-9a-f]{64}", run_id) is None:
        raise ValueError("Expected a 64-character implied-variance run identifier.")
    base = config.paths.cache_dir / "research" / "implied_variance" / "runs"
    candidates = [base / run_id / "manifest.json"] if run_id else sorted(base.glob("*/manifest.json"))
    expected = _expected_implied_years(config)
    dates = [date.date().isoformat() for date in xnys_sessions("2019-01-01", "2024-12-31")]
    compatible = []
    for path in candidates:
        try:
            saved = json.loads(path.read_text())
            key = saved["key"]
            if (saved["result"]["status"] != "complete" or not key["full_sample"]
                    or path.parent.name != _digest(key) or key["dates"] != dates
                    or key["years"] != expected or key["vix_manifest_sha256"] != vix_key
                    or set(key["surface_checksums"]) != set(dates)):
                continue
            files = ("daily.parquet", "expiries.parquet", "implied_var_vs_vix.csv")
            if any(saved["outputs"][name] != fingerprint(path.parent / name) for name in files):
                continue
            compatible.append(path)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    if len(compatible) != 1:
        raise ValueError("Require one compatible complete implied-variance run; rebuild or specify --implied-run.")
    path = compatible[0]
    frame = pd.read_parquet(path.parent / "daily.parquet", use_threads=False)
    if list(frame.date.dt.strftime("%Y-%m-%d")) != dates:
        raise ValueError("Implied-variance daily output does not match the registered session grid.")
    return frame, {"run_id": path.parent.name, "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _study_dependencies():
    root = Path(__file__).parents[1]
    modules = ("research/vrp.py", "research/run_vrp.py", "research/alignment.py", "research/run_surfaces.py",
               "research/run_implied_variance.py", "data/storage.py", "data/build.py", "config.py")
    return {"code": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in modules},
            "versions": {name: version(name) for name in ("numpy", "pandas", "pyarrow", "exchange-calendars",
                                                          "threadpoolctl")}, "python": platform.python_version()}


def run_vrp_study(config, *, start="2010-01-01", end="2021-05-06", implied_run=None, publish=False):
    if pd.Timestamp(start) < pd.Timestamp("2010-01-01") or pd.Timestamp(end) > pd.Timestamp("2021-05-06"):
        raise ValueError("Requested dates must lie within the registered VRP sample.")
    sessions = xnys_sessions(start, end)
    if sessions.empty:
        raise ValueError("A nonempty session interval is required.")
    full_sample = start == "2010-01-01" and end == "2021-05-06"
    if publish and not full_sample:
        raise ValueError("Partial runs cannot publish the historical headline table.")
    cache = config.paths.cache_dir.resolve()
    for source in (config.paths.data_dir, config.paths.lake_dir):
        if source is not None:
            source = source.resolve()
            if cache == source or cache.is_relative_to(source) or source.is_relative_to(cache):
                raise ValueError("Research caches must be separate from input directories.")
    base = cache / "research" / "vrp"
    base.mkdir(parents=True, exist_ok=True)
    with (base / "run.lock").open("a") as lock, threadpool_limits(limits=1):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A VRP study is already running in this cache.") from error
        started = time.monotonic()
        minute, minute_key = verified_minute(config)
        vix, vix_key = verified_vix(config)
        implied, implied_key = verified_implied(config, vix_key, run_id=implied_run)
        key = {"schema": 1, "dependencies": _study_dependencies(), "minute_manifest_sha256": minute_key,
               "vix_manifest_sha256": vix_key, "implied": implied_key, "start": start, "end": end,
               "full_sample": full_sample, "settings": {"horizon_sessions": 21, "annual_sessions": 252,
                   "notional": 1.0, "initial_equity": 1.0, "threads": 1}}
        output = base / "runs" / _digest(key)
        manifest = output / "manifest.json"
        files = ("daily.parquet", "trades.parquet", "cash_equity.parquet", "excluded_dates.parquet", "vrp.csv")
        cached = False
        if manifest.exists():
            try:
                saved = json.loads(manifest.read_text())
                cached = saved["key"] == key and all(saved["outputs"][name] == fingerprint(output / name) for name in files)
            except (OSError, ValueError, KeyError, TypeError):
                cached = False
        if not cached:
            tables = vrp_study(minute, vix, implied, start=start, end=end)
            for name in ("daily", "trades", "cash_equity", "excluded_dates"):
                write_frame(tables[name], output / f"{name}.parquet")
            with atomic_path(output / "vrp.csv") as temporary:
                tables["summary"].to_csv(temporary, index=False)
            result = {"status": "complete" if full_sample else "partial", "sessions": len(sessions),
                      "daily_rows": len(tables["daily"]), "trade_rows": len(tables["trades"]),
                      "summary_rows": len(tables["summary"]), "run_id": output.name,
                      "wall_seconds": time.monotonic() - started}
            saved = {"key": _numeric_json(key), "result": result,
                     "outputs": {name: fingerprint(output / name) for name in files}}
            write_json(saved, manifest)
        if publish:
            with atomic_path(config.paths.results_dir / "published" / "vrp.csv") as temporary:
                temporary.write_bytes((output / "vrp.csv").read_bytes())
        result = {**saved["result"], "cached": cached, "published": publish,
                  "invocation_seconds": time.monotonic() - started}
        print(json.dumps(result), flush=True)
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default="2021-05-06")
    parser.add_argument("--implied-run")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    run_vrp_study(load_config(args.config), start=args.start, end=args.end,
                  implied_run=args.implied_run, publish=args.publish)


if __name__ == "__main__":
    main()
