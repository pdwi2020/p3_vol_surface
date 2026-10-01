"""Historical cache build with atomic stage checkpoints and numeric progress."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from p3.config import load_config
from p3.data.kaggle_iv import build_kaggle_cache
from p3.data.minute_bars import build_minute_cache
from p3.data.optionsdx import build_optionsdx_cache
from p3.data.quality import build_quality_cache, crosscheck
from p3.data.rates import DISCOUNT_SOURCE, ZeroCurve, load_zero_curve
from p3.data.storage import DailyParquet, atomic_path, write_json
from p3.data.vix import build_vix_cache


def fingerprint(path):
    stat = Path(path).stat()
    return {"name": Path(path).name, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def checkpoint(destination, inputs, build, *, settings=None, modules=(), companions=()):
    metadata = destination.with_suffix(".manifest.json")
    key = {"inputs": [fingerprint(path) for path in inputs], "settings": settings,
           "code": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in modules}}
    if destination.exists() and metadata.exists():
        saved = json.loads(metadata.read_text())
        auxiliary = {path.name: fingerprint(path) for path in companions if path.exists()}
        if (saved["key"] == key and saved["output"] == fingerprint(destination)
                and len(auxiliary) == len(companions) and saved.get("companions", {}) == auxiliary):
            print(json.dumps({"stage": str(destination.parent.name + "/" + destination.name), "status": "cached"}), flush=True)
            return saved["report"]
    start = time.monotonic()
    report = build()
    write_json({"key": key, "output": fingerprint(destination), "report": report,
                "companions": {path.name: fingerprint(path) for path in companions}}, metadata)
    print(json.dumps({"stage": str(destination.parent.name + "/" + destination.name),
                      "status": "complete", "seconds": round(time.monotonic() - start, 2), **report}), flush=True)
    return report


def validate_paths(config):
    if config.paths.lake_dir is None:
        raise ValueError("P3_LAKE_DIR is required.")
    cache = config.paths.cache_dir.resolve()
    for root in (config.paths.data_dir, config.paths.lake_dir):
        root = root.resolve()
        if cache == root or cache.is_relative_to(root) or root.is_relative_to(cache):
            raise ValueError("Historical caches must be separate from input directories.")


def build(config, *, years=range(2019, 2025), stage="all"):
    validate_paths(config)
    real, cache, lake = config.paths.data_dir / "real", config.paths.cache_dir, config.paths.lake_dir
    module_root = Path(__file__).parent
    common = [module_root / "storage.py"]
    report = {"schema_version": 1, "sources": {}, "quality": {},
              "quote_filters": config.quote_filters.model_dump(),
              "minimum_quotes_per_usable_expiry": config.calibration.min_quotes_per_smile}
    minute_output = cache / "minute_bars" / "daily.parquet"
    report["sources"]["minute_bars"] = checkpoint(
        minute_output, [real / "spy_1min_2008_2021_cleaned.csv"],
        lambda: build_minute_cache(real / "spy_1min_2008_2021_cleaned.csv", minute_output)[1],
        modules=common + [module_root / "minute_bars.py"])
    rates_file = config.rates_file()
    if not rates_file.exists():
        raise FileNotFoundError(
            f"Missing Treasury curve input: {rates_file}. Set P3_RATES_FILE or see docs/data_layer.md.")
    zero_curve = load_zero_curve(rates_file)
    curve = ZeroCurve(zero_curve)
    report["sources"]["treasury_curve"] = {
        "rows": int(len(zero_curve)), "dates": int(len(zero_curve)),
        "pillars_years": [float(column) for column in zero_curve.columns],
        "first_date": str(zero_curve.index.min().date()),
        "last_date": str(zero_curve.index.max().date()),
        "missing_observations": int(zero_curve.isna().to_numpy().sum())}
    vix_output = cache / "vix" / "daily.parquet"
    report["sources"]["vix"] = checkpoint(
        vix_output, [real / "VIXCLS.parquet"], lambda: build_vix_cache(real / "VIXCLS.parquet", vix_output),
        modules=common + [module_root / "vix.py"])
    dx_output = cache / "optionsdx" / "history.parquet"
    report["sources"]["optionsdx"] = checkpoint(
        dx_output, [real / "spy_eod_options_2020_2022.csv"],
        lambda: build_optionsdx_cache(real / "spy_eod_options_2020_2022.csv", dx_output),
        modules=common + [module_root / "quotes.py", module_root / "optionsdx.py"])
    dx = DailyParquet([dx_output])
    observed = {}
    for date in dx.dates:
        spot = dx.read(date, columns=["spot"]).spot.median()
        if pd.notna(spot) and spot > 0:
            observed[date] = (float(spot), "optionsdx_underlying_last")
    minute = pd.read_parquet(minute_output)
    for row in minute.itertuples():
        if pd.notna(row.close) and row.close > 0:
            observed[row.date] = (float(row.close), "minute_rth_close")
    kaggle_paths = []
    for year in years:
        source = lake / f"spy_options_data_{year % 100:02d}.json"
        destination = cache / "kaggle_iv" / f"{year}.parquet"
        report["sources"][f"kaggle_iv_{year}"] = checkpoint(
            destination, [source, minute_output, dx_output],
            lambda s=source, d=destination: build_kaggle_cache(s, d, observed),
            modules=common + [module_root / "quotes.py", module_root / "kaggle_iv.py"],
            settings={"spot_precedence": ["chain", "minute_rth_close", "optionsdx_underlying_last", "proxy"]})
        kaggle_paths.append(destination)
    if stage == "ingest":
        write_json(report, cache / "ingestion_quality.json")
        return report
    kaggle = DailyParquet(kaggle_paths)
    filtered = {}
    for name, reader, inputs in (("kaggle_iv", kaggle, kaggle_paths), ("optionsdx", dx, [dx_output])):
        filtered[name] = []
        for year in sorted({date.year for date in reader.dates}):
            destination = cache / "filtered" / name / f"{year}.parquet"
            report["quality"][f"{name}_{year}"] = checkpoint(
                destination, inputs + [rates_file],
                lambda r=reader, y=year, d=destination, s=name: build_quality_cache(
                    r, y, d, config, source=s, curve=curve),
                settings={"filters": config.quote_filters.model_dump(),
                          "min_quotes": config.calibration.min_quotes_per_smile,
                          "discount_source": DISCOUNT_SOURCE},
                modules=common + [module_root / "quality.py", module_root / "rates.py"]
                + [module_root.parent / file for file in (
                    "data_loader.py", "forward.py", "implied_vol.py")],
                companions=[destination.with_name(destination.stem + "_forwards.parquet")])
            filtered[name].append(destination)
    result = crosscheck(kaggle, dx, DailyParquet(filtered["kaggle_iv"]), DailyParquet(filtered["optionsdx"]))
    published = config.paths.results_dir / "published"
    with atomic_path(published / "source_crosscheck.csv") as temporary:
        result.to_csv(temporary, index=False)
    write_json(report, published / "data_quality.json")
    print(json.dumps({"status": "complete", "crosscheck": result.to_dict("records")}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--stage", choices=["ingest", "all"], default="all")
    args = parser.parse_args()
    build(load_config(args.config), stage=args.stage)


if __name__ == "__main__":
    main()
