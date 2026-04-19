#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from p3.config import load_config
from p3.daily_snapshot import append_progress_log, idempotent_snapshot, summarize_accrual


def _snapshot_dir(config) -> Path:
    return config.paths.cache_dir / config.market.underlier.lower()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    result = idempotent_snapshot(config)
    snapshot_dir = _snapshot_dir(config)
    append_progress_log(snapshot_dir / ".accrual.jsonl", result)
    accrual = summarize_accrual(snapshot_dir)

    manifest = result.get("manifest") if isinstance(result.get("manifest"), dict) else {}
    date_value = result.get("date") or manifest.get("snapshot_date") or "unknown"
    n_rows = manifest.get("n_rows", "na")
    first_capture = accrual["first"] or "none"
    dates_captured = len(accrual["dates_captured"])
    print(
        f"SNAPSHOT date={date_value} status={result['status']} "
        f"n_rows={n_rows} first_capture={first_capture} dates_captured={dates_captured}"
    )
    return 1 if result["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
