"""Checkpointed empirical roughness and a registered historical pricing smile."""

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
from p3.data.storage import DailyParquet, atomic_path, write_frame, write_json
from p3.research.alignment import align_daily, finite_values, xnys_sessions
from p3.research.rough_pricing import ETAS, RHOS, pricing_study, select_smile
from p3.research.roughness import roughness_study
from p3.research.run_forecasts import _comparison_checkpoint
from p3.research.run_implied_variance import verified_surface_day
from p3.research.run_surfaces import _dependencies, _digest, _input_key
from p3.research.run_vrp import verified_minute


def _study_dependencies():
    root = Path(__file__).parents[1]
    modules = ("research/roughness.py", "research/rough_pricing.py", "research/run_roughness.py",
               "research/run_forecasts.py", "research/alignment.py", "rbergomi.py", "implied_vol.py",
               "research/run_vrp.py", "research/run_implied_variance.py", "research/run_surfaces.py",
               "data/storage.py", "data/build.py", "config.py")
    return {"code": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in modules},
            "versions": {name: version(name) for name in ("numpy", "pandas", "scipy", "pyarrow",
                                                          "exchange-calendars", "threadpoolctl")},
            "python": platform.python_version()}


def _select_historical_smile(config):
    cache = config.paths.cache_dir
    key = _input_key(cache, 2019, _dependencies(), config.rates_file())
    reader = DailyParquet([cache / "filtered" / "kaggle_iv" / "2019.parquet"])
    for date in xnys_sessions("2019-01-01", "2019-12-31"):
        report, checksum = verified_surface_day(cache, key, date)
        if date not in reader.groups:
            continue
        smile, metadata = select_smile(reader.read(date), report["svi"])
        if smile is not None:
            return smile, metadata, {"surface_key": _digest(key), "date": date.date().isoformat(),
                                      "surface_sha256": checksum}
    return None, None, {"surface_key": _digest(key), "status": "no_eligible_smile"}


def run_roughness_study(config, *, bootstrap_reps=1000, publish=False):
    if bootstrap_reps < 1 or (publish and bootstrap_reps != 1000):
        raise ValueError("Publication requires the registered 1000 bootstrap replications.")
    cache = config.paths.cache_dir.resolve()
    for source in (config.paths.data_dir, config.paths.lake_dir):
        if source is not None:
            source = source.resolve()
            if cache == source or cache.is_relative_to(source) or source.is_relative_to(cache):
                raise ValueError("Research caches must be separate from input directories.")
    base = cache / "research" / "roughness"
    base.mkdir(parents=True, exist_ok=True)
    with (base / "run.lock").open("a") as lock, threadpool_limits(limits=1):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A roughness study is already running in this cache.") from error
        started = time.monotonic()
        minute, minute_key = verified_minute(config)
        aligned = align_daily(minute.set_index("date"), "2008-01-22", "2021-05-06")
        rv = finite_values(aligned.data.rv, nonnegative=True).where(aligned.data.complete_session.eq(True))
        smile, metadata, selection_key = _select_historical_smile(config)
        key = {"schema": 1, "minute_manifest_sha256": minute_key, "selection": selection_key,
               "dependencies": _study_dependencies(), "settings": {"bootstrap_reps": bootstrap_reps,
                   "block_length": 100, "seed": 1729, "eta_grid": list(ETAS), "rho_grid": list(RHOS),
                   "grid_paths": 4096, "final_paths": 16384, "steps": 128,
                   "grid_seed": 1701, "final_seed": 1702, "threads": 1}}
        output = base / "runs" / _digest(key)
        checkpoint_dir = base / "checkpoints" / output.name

        def progress(value):
            write_json(value, base / "progress.json")
            print(json.dumps(value), flush=True)

        def build_roughness():
            summary, bootstrap = roughness_study(rv, reps=bootstrap_reps, progress=progress)
            return {"summary": summary.to_dict("records"), "bootstrap": bootstrap.to_dict("records")}

        roughness, cached = _comparison_checkpoint(checkpoint_dir / "roughness.json", key, build_roughness)
        estimate_rows = [row for row in roughness["summary"] if row["kind"] == "roughness_estimate" and row["q"] == 2]
        h = estimate_rows[0]["h"]

        def checkpoint(name, build):
            report, reused = _comparison_checkpoint(checkpoint_dir / f"{name}.json", key, build)
            progress({"stage": "rough_pricing", "checkpoint": name, "cached": reused})
            return report

        pricing = pricing_study(smile, metadata, float(h) if h is not None else np.nan, checkpoint=checkpoint)
        summary = pd.concat([pd.DataFrame(roughness["summary"]), pricing], ignore_index=True)
        summary = summary.reindex(columns=sorted(summary.columns))
        inputs = aligned.data.assign(rv=rv, log_sigma=.5 * np.log(rv.where(rv > 0))).reset_index()
        write_frame(inputs, output / "daily.parquet")
        write_frame(aligned.excluded.reset_index(), output / "excluded_dates.parquet")
        write_frame(pd.DataFrame(roughness["bootstrap"]), output / "bootstrap.parquet")
        write_frame(smile if smile is not None else pd.DataFrame(columns=["date", "strike"]), output / "smile.parquet")
        with atomic_path(output / "roughness.csv") as temporary:
            summary.to_csv(temporary, index=False)
        if publish:
            with atomic_path(config.paths.results_dir / "published" / "roughness.csv") as temporary:
                temporary.write_bytes((output / "roughness.csv").read_bytes())
        pricing_status = pricing.loc[pricing.kind.isin(["pricing_status", "pricing_final"]), "status"].iloc[-1]
        result = {"status": "complete" if bootstrap_reps == 1000 else "partial", "run_id": output.name,
                  "sessions": len(rv), "rv_observations": int(rv.notna().sum()), "summary_rows": len(summary),
                  "cached_roughness": cached, "h_q2": h, "pricing_status": str(pricing_status),
                  "wall_seconds": time.monotonic() - started, "published": publish}
        files = ("daily.parquet", "excluded_dates.parquet", "bootstrap.parquet", "smile.parquet", "roughness.csv")
        write_json({"key": key, "result": result, "outputs": {name: fingerprint(output / name) for name in files}},
                   output / "manifest.json")
        progress({"stage": "complete", **result})
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--bootstrap-reps", type=int, default=1000)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    run_roughness_study(load_config(args.config), bootstrap_reps=args.bootstrap_reps, publish=args.publish)


if __name__ == "__main__":
    main()
