"""Checkpointed implied-variance study using verified daily surface fits."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from p3.config import load_config
from p3.data.build import fingerprint
from p3.data.storage import DailyParquet, atomic_path, write_frame, write_json
from p3.research.alignment import xnys_sessions
from p3.research.implied_variance import implied_variance_day, study_tables
from p3.research.run_surfaces import _day_checkpoint, _dependencies, _digest, _input_key, _numeric_json


def verified_forwards(cache, year):
    path = cache / "filtered" / "kaggle_iv" / f"{year}_forwards.parquet"
    manifest = json.loads(path.with_name(f"{year}.manifest.json").read_text())
    record = fingerprint(path)
    if manifest.get("companions", {}).get(path.name) != record:
        raise ValueError("Forward cache fingerprint is stale; rebuild the data layer.")
    return path, record


def verified_vix(config):
    path = config.paths.cache_dir / "vix" / "daily.parquet"
    manifest_path = path.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text())
    root = Path(__file__).parents[1]
    code = {name: hashlib.sha256((root / "data" / name).read_bytes()).hexdigest()
            for name in ("storage.py", "vix.py")}
    if (manifest["output"] != fingerprint(path) or manifest["key"]["code"] != code
            or manifest["key"]["inputs"] != [fingerprint(config.paths.data_dir / "real" / "VIXCLS.parquet")]
            or manifest["key"]["settings"] is not None):
        raise ValueError("VIX cache fingerprint is stale; rebuild the data layer.")
    return pd.read_parquet(path, use_threads=False), hashlib.sha256(manifest_path.read_bytes()).hexdigest()


def verified_surface_day(cache, key, date):
    path = cache / "research" / "surfaces" / "checkpoints" / _digest(key) / f"{date.date().isoformat()}.json"
    if not path.exists():
        raise ValueError("Compatible daily surface checkpoint unavailable; run research-surfaces first.")
    saved = json.loads(path.read_text())
    if (saved.get("key") != key or saved.get("report", {}).get("date") != date.date().isoformat()
            or saved.get("report_sha256") != _digest(saved["report"])):
        raise ValueError("Daily surface checkpoint checksum or provenance mismatch.")
    return saved["report"], saved["report_sha256"]


def run_implied_variance_study(config, *, start="2019-01-01", end="2024-12-31", limit=None, publish=False):
    if pd.Timestamp(start) < pd.Timestamp("2019-01-01") or pd.Timestamp(end) > pd.Timestamp("2024-12-31"):
        raise ValueError("Requested dates must lie within the registered option sample.")
    sessions = xnys_sessions(start, end)
    if not len(sessions) or (limit is not None and limit < 1):
        raise ValueError("Use a nonempty session interval and a positive optional limit.")
    full_sample = start == "2019-01-01" and end == "2024-12-31" and limit is None
    if publish and not full_sample:
        raise ValueError("Partial runs cannot publish the historical headline table.")
    cache = config.paths.cache_dir.resolve()
    for source in (config.paths.data_dir, config.paths.lake_dir):
        if source is not None:
            source = source.resolve()
            if cache == source or cache.is_relative_to(source) or source.is_relative_to(cache):
                raise ValueError("Research caches must be separate from input directories.")
    selected = sessions[:limit] if limit is not None else sessions
    base = cache / "research" / "implied_variance"
    base.mkdir(parents=True, exist_ok=True)
    with (base / "run.lock").open("a") as lock, threadpool_limits(limits=1):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("An implied-variance study is already running in this cache.") from error
        started = time.monotonic()
        dependencies = _dependencies()
        root = Path(__file__).parents[1]
        study_code = {name: hashlib.sha256((root / "research" / name).read_bytes()).hexdigest()
                      for name in ("implied_variance.py", "run_implied_variance.py")}
        years = sorted(set(selected.year))
        surface_keys = {year: _input_key(cache, year, dependencies, config.rates_file())
                        for year in years}
        keys, forward_frames = {}, []
        for year in years:
            path, record = verified_forwards(cache, year)
            keys[year] = {"schema": 1, "surface_key": _digest(surface_keys[year]),
                          "forwards": record, "study_code": study_code,
                          "settings": {"target_dte": 30, "min_dte": 7, "max_dte": 60,
                                       "max_added_points": 2000, "threads": 1}}
            forward_frames.append(pd.read_parquet(path, use_threads=False))
        forward_days = dict(tuple(pd.concat(forward_frames, ignore_index=True).groupby("date")))
        vix, vix_key = verified_vix(config)
        reader = DailyParquet([cache / "kaggle_iv" / f"{year}.parquet" for year in years])
        reports, checksums, cached_count = [], {}, 0
        for position, date in enumerate(selected):
            surface, checksum = verified_surface_day(cache, surface_keys[date.year], date)
            date_string = date.date().isoformat()
            checksums[date_string] = checksum
            key = {**keys[date.year], "surface_report_sha256": checksum}
            destination = base / "checkpoints" / _digest(keys[date.year]) / f"{date_string}.json"

            def build_day(current=date, fits=surface["svi"]):
                raw = reader.read(current) if current in reader.groups else pd.DataFrame()
                return implied_variance_day(raw, forward_days.get(current, pd.DataFrame()), fits, current)

            report, cached, seconds = _day_checkpoint(destination, key, date, build_day)
            reports.append(report)
            cached_count += int(cached)
            print(json.dumps({"stage": "implied_variance", "date": date_string, "completed": position + 1,
                              "total": len(selected), "cached": cached, "seconds": round(seconds, 3),
                              "observed_status": report["observed"]["status"],
                              "svi_filled_status": report["svi_filled"]["status"]}), flush=True)
        run_key = {"years": keys, "surface_checksums": checksums, "vix_manifest_sha256": vix_key,
                   "dates": [date.date().isoformat() for date in selected], "full_sample": full_sample}
        destination = base / "runs" / _digest(run_key)
        daily, expiries, summary = study_tables(reports, vix)
        write_frame(daily, destination / "daily.parquet")
        write_frame(expiries, destination / "expiries.parquet")
        filename = "implied_var_vs_vix.csv"
        with atomic_path(destination / filename) as temporary:
            summary.to_csv(temporary, index=False)
        if publish:
            with atomic_path(config.paths.results_dir / "published" / filename) as temporary:
                summary.to_csv(temporary, index=False)
        result = {"status": "complete" if full_sample else "partial", "sessions": len(selected),
                  "source_dates": int(daily.source_present.sum()), "cached_days": cached_count,
                  "observed_dates": int(daily.observed_variance.notna().sum()),
                  "svi_filled_dates": int(daily.svi_filled_variance.notna().sum()),
                  "wall_seconds": time.monotonic() - started, "published": publish, "run_id": destination.name}
        write_json({"key": _numeric_json(run_key), "result": result,
                    "outputs": {name: fingerprint(destination / name)
                                for name in ("daily.parquet", "expiries.parquet", filename)}},
                   destination / "manifest.json")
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
    run_implied_variance_study(load_config(args.config), start=args.start, end=args.end,
                               limit=args.limit, publish=args.publish)


if __name__ == "__main__":
    main()
