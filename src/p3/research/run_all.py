"""Sequential historical research workflow with persisted stage status."""

from __future__ import annotations

import argparse
import fcntl
import json
import time
from contextlib import redirect_stdout

from threadpoolctl import threadpool_limits

from p3.config import load_config
from p3.data.build import fingerprint
from p3.data.storage import write_json
from p3.research.figures import FIGURES, TABLES, render_figures
from p3.research.run_forecasts import run_forecast_study
from p3.research.run_implied_variance import run_implied_variance_study
from p3.research.run_roughness import run_roughness_study
from p3.research.run_surfaces import run_surface_study
from p3.research.run_vrp import run_vrp_study


def run_research(config):
    cache = config.paths.cache_dir.resolve()
    for source in (config.paths.data_dir, config.paths.lake_dir):
        if source is not None:
            source = source.resolve()
            if cache == source or cache.is_relative_to(source) or source.is_relative_to(cache):
                raise ValueError("Research caches must be separate from input directories.")
    base = cache / "research" / "full"
    base.mkdir(parents=True, exist_ok=True)
    with (base / "run.lock").open("a") as lock, threadpool_limits(limits=1):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A combined research run is already active.") from error
        started, completed = time.monotonic(), {}
        stages = (("surface_pca", run_surface_study), ("implied_variance", run_implied_variance_study),
                  ("vrp", run_vrp_study), ("forecasts", run_forecast_study), ("roughness", run_roughness_study),
                  ("figures", render_figures))
        for stage, run in stages:
            progress = {"status": "running", "stage": stage, "completed_stages": list(completed),
                        "elapsed_seconds": time.monotonic() - started}
            write_json(progress, base / "progress.json")
            print(json.dumps(progress), flush=True)
            options = {} if stage == "figures" else {"publish": True}
            if stage in ("vrp", "forecasts"):
                options["implied_run"] = completed["implied_variance"]["run_id"]
            try:
                with (base / f"{stage}.log").open("w") as log, redirect_stdout(log):
                    result = run(config, **options)
                if result["status"] != "complete":
                    raise ValueError("A full research stage returned a partial result.")
                completed[stage] = result
            except Exception as error:
                write_json({**progress, "status": "failed", "error_type": type(error).__name__},
                           base / "progress.json")
                raise
        published = config.paths.results_dir / "published"
        files = {name: fingerprint(published / name) for name in TABLES}
        files.update({f"figures/{name}": fingerprint(published / "figures" / name) for name in FIGURES})
        result = {"status": "complete", "stages": completed, "wall_seconds": time.monotonic() - started,
                  "published_outputs": files}
        write_json(result, base / "manifest.json")
        write_json({"status": "complete", "stage": "complete", "wall_seconds": result["wall_seconds"]},
                   base / "progress.json")
        print(json.dumps(result), flush=True)
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    run_research(load_config(args.config))


if __name__ == "__main__":
    main()
