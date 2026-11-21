from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.realtime_news_collector_marketaux_v2 import (
    DEFAULT_LOG_RETENTION_DAYS,
    log_jsonl,
    prune_jsonl_log,
)


def test_marketaux_log_prunes_records_older_than_30_days(tmp_path: Path) -> None:
    path = tmp_path / "collector.jsonl"
    now = pd.Timestamp("2026-11-22T00:00:00Z")
    old = {"timestamp_utc": (now - pd.Timedelta(days=31)).isoformat(), "status": "OLD"}
    recent = {"timestamp_utc": (now - pd.Timedelta(days=2)).isoformat(), "status": "RECENT"}
    boundary = {"cycle_utc": (now - pd.Timedelta(days=30)).isoformat(), "status": "BOUNDARY"}
    path.write_text(
        "\n".join(json.dumps(row) for row in (old, recent, boundary)) + "\n",
        encoding="utf-8",
    )

    removed = prune_jsonl_log(path, retention_days=30, now=now)

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert removed == 1
    assert [row["status"] for row in rows] == ["RECENT", "BOUNDARY"]
    assert not path.with_suffix(".jsonl.tmp").exists()


def test_marketaux_log_preserves_unparseable_lines_and_removes_old_rows(tmp_path: Path) -> None:
    path = tmp_path / "collector.jsonl"
    now = pd.Timestamp("2026-11-22T00:00:00Z")
    old = {"timestamp_utc": (now - pd.Timedelta(days=45)).isoformat(), "status": "OLD"}
    recent = {"cycle_utc": (now - pd.Timedelta(hours=1)).isoformat(), "status": "RECENT"}
    path.write_text(
        json.dumps(old) + "\nnot-json\n" + json.dumps(recent) + "\n",
        encoding="utf-8",
    )

    removed = prune_jsonl_log(path, retention_days=30, now=now)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert removed == 1
    assert lines[0] == "not-json"
    assert json.loads(lines[1])["status"] == "RECENT"


def test_marketaux_log_append_runs_automatic_30_day_cleanup(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "collector.jsonl"
    old = {
        "timestamp_utc": (
            pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=31)
        ).isoformat(),
        "status": "OLD",
    }
    path.write_text(json.dumps(old) + "\n", encoding="utf-8)
    monkeypatch.setattr(
        "scripts.realtime_news_collector_marketaux_v2.DEFAULT_LOG_RETENTION_DAYS",
        30,
    )

    log_jsonl(
        path,
        {"timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(), "status": "NEW"},
    )

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert DEFAULT_LOG_RETENTION_DAYS == 30
    assert [row["status"] for row in rows] == ["NEW"]
