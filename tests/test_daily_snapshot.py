from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from unittest.mock import patch

from p3.daily_snapshot import append_progress_log, idempotent_snapshot, summarize_accrual


def test_idempotent_skips_weekend(base_config, monkeypatch):
    monkeypatch.setattr("p3.daily_snapshot._today_in_new_york", lambda: date(2026, 4, 18))
    with patch("p3.daily_snapshot.download_live_snapshot") as mock_download:
        result = idempotent_snapshot(base_config)
    assert result == {"status": "skipped_non_trading", "date": "2026-04-18"}
    mock_download.assert_not_called()


def test_idempotent_skips_already_captured(base_config, monkeypatch):
    today = date(2026, 4, 20)
    snapshot_dir = base_config.paths.cache_dir / base_config.market.underlier.lower()
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    (snapshot_dir / "snapshot_20260420.csv").write_text("date\n2026-04-20\n", encoding="utf-8")
    monkeypatch.setattr("p3.daily_snapshot._today_in_new_york", lambda: today)
    with patch("p3.daily_snapshot.download_live_snapshot") as mock_download:
        result = idempotent_snapshot(base_config)
    assert result == {"status": "skipped_already_captured", "date": "2026-04-20"}
    mock_download.assert_not_called()


def test_idempotent_retries_on_transient_failure(base_config):
    manifest = {"snapshot_date": "2026-04-20", "n_rows": 3412}
    side_effects = [RuntimeError("transient"), RuntimeError("transient"), manifest]
    with (
        patch("p3.daily_snapshot.download_live_snapshot", side_effect=side_effects) as mock_download,
        patch("p3.daily_snapshot.random.uniform", return_value=1.0),
        patch("p3.daily_snapshot.time.sleep") as mock_sleep,
    ):
        result = idempotent_snapshot(base_config, today=date(2026, 4, 20))
    assert result == {
        "status": "captured",
        "date": "2026-04-20",
        "attempts": 3,
        "manifest": manifest,
    }
    assert mock_download.call_count == 3
    assert mock_sleep.call_count == 2


def test_idempotent_gives_up_after_five_failures(base_config):
    with (
        patch("p3.daily_snapshot.download_live_snapshot", side_effect=RuntimeError("transient")) as mock_download,
        patch("p3.daily_snapshot.random.uniform", return_value=1.0),
        patch("p3.daily_snapshot.time.sleep") as mock_sleep,
    ):
        result = idempotent_snapshot(base_config, today=date(2026, 4, 20))
    assert result == {
        "status": "failed",
        "date": "2026-04-20",
        "error": "transient",
        "attempts": 5,
    }
    assert mock_download.call_count == 5
    assert mock_sleep.call_count == 4


def test_append_progress_log_jsonl(tmp_path: Path):
    log_path = tmp_path / ".accrual.jsonl"
    append_progress_log(log_path, {"status": "captured", "date": "2026-04-19", "attempts": 1})
    append_progress_log(log_path, {"status": "skipped_non_trading", "date": "2026-04-20"})
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert all("ts" in item and "status" in item and "date" in item for item in parsed)


def test_summarize_accrual(tmp_path: Path):
    for stamp in ("20260413", "20260415", "20260417"):
        (tmp_path / f"snapshot_{stamp}.csv").write_text("placeholder\n", encoding="utf-8")
    summary = summarize_accrual(tmp_path)
    assert summary == {
        "dates_captured": ["2026-04-13", "2026-04-15", "2026-04-17"],
        "first": "2026-04-13",
        "last": "2026-04-17",
        "gap_days": 2,
    }
