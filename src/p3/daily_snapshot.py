"""Daily snapshot accrual helpers for building the Week 3 PCA history.

The PCA stage needs many distinct option-snapshot dates, so this module focuses
on safe daily accrual: skip non-trading days, skip dates already captured, and
retry transient download failures without changing the core downloader.
"""

from __future__ import annotations

import json
import random
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from p3.config import P3Config
from p3.data_loader import download_live_snapshot


_BACKOFF_SECONDS = (2, 4, 8, 16, 32)
_NEW_YORK_TZ = ZoneInfo("America/New_York")


def _snapshot_dir(config: P3Config) -> Path:
    return config.paths.cache_dir / config.market.underlier.lower()


def _today_in_new_york() -> date:
    return datetime.now(_NEW_YORK_TZ).date()


def _is_trading_day(day: date) -> bool:
    # US market holidays are not enumerated here; users can extend that policy via config later.
    return day.weekday() < 5


def _snapshot_path(snapshot_dir: Path, snapshot_day: date) -> Path:
    return snapshot_dir / f"snapshot_{snapshot_day:%Y%m%d}.csv"


def _result_date(result: dict[str, object]) -> str | None:
    explicit = result.get("date")
    if isinstance(explicit, str):
        return explicit
    manifest = result.get("manifest")
    if isinstance(manifest, dict):
        snapshot_date = manifest.get("snapshot_date")
        if isinstance(snapshot_date, str):
            return snapshot_date
    return None


def idempotent_snapshot(
    config: P3Config,
    today: date | None = None,
    force: bool = False,
) -> dict[str, object]:
    snapshot_day = today or _today_in_new_york()
    snapshot_date = snapshot_day.isoformat()
    if not _is_trading_day(snapshot_day):
        return {"status": "skipped_non_trading", "date": snapshot_date}

    snapshot_path = _snapshot_path(_snapshot_dir(config), snapshot_day)
    if snapshot_path.exists() and not force:
        return {"status": "skipped_already_captured", "date": snapshot_date}

    last_error: Exception | None = None
    for attempt, backoff_seconds in enumerate(_BACKOFF_SECONDS, start=1):
        try:
            manifest = download_live_snapshot(config)
            result_date = snapshot_date
            manifest_date = manifest.get("snapshot_date")
            if isinstance(manifest_date, str):
                result_date = manifest_date
            return {
                "status": "captured",
                "date": result_date,
                "attempts": attempt,
                "manifest": manifest,
            }
        except Exception as exc:  # noqa: BLE001 - cron harness must absorb transient failures
            last_error = exc
            if attempt == len(_BACKOFF_SECONDS):
                break
            time.sleep(backoff_seconds * random.uniform(0.5, 1.5))

    return {
        "status": "failed",
        "date": snapshot_date,
        "error": str(last_error) if last_error is not None else "unknown error",
        "attempts": len(_BACKOFF_SECONDS),
    }


def append_progress_log(log_path: Path, result: dict[str, object]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "ts": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "date": _result_date(result),
        **result,
    }
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
        handle.flush()


def summarize_accrual(snapshot_dir: Path) -> dict[str, object]:
    captured = sorted(
        {
            datetime.strptime(path.stem.removeprefix("snapshot_"), "%Y%m%d").date()
            for path in snapshot_dir.glob("snapshot_*.csv")
            if path.is_file()
        }
    )
    if not captured:
        return {"dates_captured": [], "first": None, "last": None, "gap_days": 0}

    first = captured[0]
    last = captured[-1]
    captured_set = set(captured)
    gap_days = 0
    cursor = first
    while cursor <= last:
        if _is_trading_day(cursor) and cursor not in captured_set:
            gap_days += 1
        cursor += timedelta(days=1)

    return {
        "dates_captured": [item.isoformat() for item in captured],
        "first": first.isoformat(),
        "last": last.isoformat(),
        "gap_days": gap_days,
    }
