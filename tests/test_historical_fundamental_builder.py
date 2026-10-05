from datetime import datetime, timezone
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_historical_fundamental as builder
from trading_system.fundamental.schema import NewsEvent

UTC = timezone.utc


def _scheduled_event() -> NewsEvent:
    return NewsEvent(
        event_id="ff-1",
        published_at=datetime(2025, 1, 6, 12, 0, tzinfo=UTC),
        event_at=datetime(2025, 1, 6, 12, 0, tzinfo=UTC),
        source="ForexFactory",
        title="US CPI",
        event_type="economic_calendar",
        impact="high",
        currency="USD",
        scheduled=True,
        importance_stars=3,
        usd_relevance=1.0,
        gold_relevance=0.9,
        gold_bias="neutral",
        usd_bias="bullish",
        confidence=0.9,
        topics=("calendar", "currency_usd"),
    )


def _breaking_event() -> NewsEvent:
    return NewsEvent(
        event_id="gdelt-1",
        published_at=datetime(2025, 1, 6, 12, 15, tzinfo=UTC),
        event_at=None,
        source="GDELT",
        title="ACTOR fight ACTOR",
        event_type="geopolitical",
        impact="high",
        currency=None,
        scheduled=False,
        importance_stars=None,
        usd_relevance=0.6,
        gold_relevance=0.9,
        gold_bias="bullish",
        usd_bias="neutral",
        confidence=0.9,
        topics=("geopolitics",),
    )


def test_builder_separates_scheduled_and_breaking_layers(tmp_path, monkeypatch):
    output = tmp_path / "news_events.parquet"
    monkeypatch.setattr(
        builder,
        "ensure_forexfactory_calendar_months",
        lambda start, end: {"missing": 1, "fetched": 1, "failed": 0},
    )
    monkeypatch.setattr(
        builder,
        "fetch_forexfactory_calendar_range",
        lambda start, end, auto_populate=False: [_scheduled_event()],
    )
    monkeypatch.setattr(
        builder,
        "fetch_gdelt_breaking_events_day",
        lambda day, **kwargs: [_breaking_event()],
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_historical_fundamental.py",
            "--start",
            "2025-01-06",
            "--end",
            "2025-01-06",
            "--output",
            str(output),
            "--breaking-source",
            "gdelt",
        ],
    )

    builder.main()

    frame = pd.read_parquet(output)
    assert len(frame) == 2
    assert int(frame["scheduled"].sum()) == 1
    assert int((~frame["scheduled"]).sum()) == 1
    assert set(frame["source"]) == {"ForexFactory", "GDELT"}
    assert "usd_bias" in frame.columns
    assert set(frame["usd_bias"]) == {"bullish", "neutral"}


def test_builder_records_gdelt_unavailable_day_in_daily_context_status(tmp_path, monkeypatch):
    context_output = tmp_path / "macro_context.parquet"
    events_output = tmp_path / "news_events.parquet"

    def fail_context(day):
        raise RuntimeError("synthetic GDELT outage")

    monkeypatch.setattr(builder, "fetch_gdelt_daily_context", fail_context)
    monkeypatch.setattr(
        builder,
        "fetch_forexfactory_calendar_range",
        lambda start, end, auto_populate=False: [],
    )
    monkeypatch.setattr(
        builder,
        "ensure_forexfactory_calendar_months",
        lambda start, end: {"missing": 0, "fetched": 0, "failed": 0},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_historical_fundamental.py",
            "--start",
            "2025-06-15",
            "--end",
            "2025-06-15",
            "--output",
            str(events_output),
            "--calendar-source",
            "none",
            "--breaking-source",
            "gdelt_daily_context",
            "--gdelt-daily-context-output",
            str(context_output),
        ],
    )

    builder.main()

    context = pd.read_parquet(context_output)
    assert len(context) == 1
    assert context.iloc[0]["availability_status"] == "unavailable"
    assert context.iloc[0]["source_kind"] == "unavailable"
    assert "synthetic GDELT outage" in context.iloc[0]["availability_error"]


def test_builder_does_not_write_empty_parquet(tmp_path, monkeypatch):
    output = tmp_path / "empty.parquet"
    monkeypatch.setattr(
        builder,
        "ensure_forexfactory_calendar_months",
        lambda start, end: {"missing": 0, "fetched": 0, "failed": 0},
    )
    monkeypatch.setattr(
        builder,
        "fetch_forexfactory_calendar_range",
        lambda start, end, auto_populate=False: [],
    )
    monkeypatch.setattr(
        builder,
        "fetch_gdelt_breaking_events_day",
        lambda day, **kwargs: [],
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_historical_fundamental.py",
            "--start",
            "2025-01-06",
            "--end",
            "2025-01-06",
            "--output",
            str(output),
            "--breaking-source",
            "gdelt",
        ],
    )

    with pytest.raises(SystemExit, match="zero events"):
        builder.main()

    assert not output.exists()


def test_builder_writes_non_causal_gdelt_daily_context(tmp_path, monkeypatch):
    output = tmp_path / "news_events.parquet"
    context_output = tmp_path / "macro_context.parquet"

    monkeypatch.setattr(
        builder,
        "ensure_forexfactory_calendar_months",
        lambda start, end: {"missing": 0, "fetched": 0, "failed": 0},
    )
    monkeypatch.setattr(
        builder,
        "fetch_forexfactory_calendar_range",
        lambda start, end, auto_populate=False: [_scheduled_event()],
    )
    monkeypatch.setattr(
        builder,
        "fetch_gdelt_breaking_events_day",
        lambda day, **kwargs: [_breaking_event()],
    )
    monkeypatch.setattr(
        builder,
        "fetch_gdelt_daily_context",
        lambda day: type(
            "Context",
            (),
            {
                "to_dict": lambda self: {
                    "day": day.isoformat(),
                    "raw_rows": 10,
                    "candidate_rows": 1,
                    "top_roots": "19=1",
                    "max_num_sources": 3,
                    "max_num_articles": 4,
                    "dateadded_width": 8,
                    "dateadded_intraday": False,
                    "causal": False,
                    "note": "date-level context only",
                }
            },
        )(),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_historical_fundamental.py",
            "--start",
            "2025-01-06",
            "--end",
            "2025-01-06",
            "--output",
            str(output),
            "--gdelt-daily-context-output",
            str(context_output),
        ],
    )

    builder.main()

    context = pd.read_parquet(context_output)
    assert len(context) == 1
    assert bool(context.iloc[0]["causal"]) is False
    assert context.iloc[0]["dateadded_width"] == 8


def test_builder_daily_context_mode_avoids_intraday_gdelt_requests(tmp_path, monkeypatch):
    context_output = tmp_path / "gdelt_daily_context.parquet"
    events_output = tmp_path / "news_events.parquet"

    def fail_intraday(*args, **kwargs):
        raise AssertionError("daily-context mode must not request 15-minute GDELT exports")

    monkeypatch.setattr(builder, "fetch_gdelt_breaking_events_day", fail_intraday)
    monkeypatch.setattr(
        builder,
        "fetch_gdelt_daily_context",
        lambda day: type(
            "Context",
            (),
            {
                "to_dict": lambda self: {
                    "day": day.isoformat(),
                    "raw_rows": 10,
                    "candidate_rows": 1,
                    "top_roots": "19=1",
                    "max_num_sources": 3,
                    "max_num_articles": 4,
                    "dateadded_width": 8,
                    "dateadded_intraday": False,
                    "causal": False,
                    "note": "date-level context only",
                }
            },
        )(),
    )
    monkeypatch.setattr(
        builder,
        "fetch_forexfactory_calendar_range",
        lambda start, end, auto_populate=False: [],
    )
    monkeypatch.setattr(
        builder,
        "ensure_forexfactory_calendar_months",
        lambda start, end: {"missing": 0, "fetched": 0, "failed": 0},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_historical_fundamental.py",
            "--start",
            "2025-01-06",
            "--end",
            "2025-01-07",
            "--output",
            str(events_output),
            "--calendar-source",
            "none",
            "--breaking-source",
            "gdelt_daily_context",
            "--gdelt-daily-context-output",
            str(context_output),
        ],
    )

    builder.main()

    context = pd.read_parquet(context_output)
    assert len(context) == 2
    assert not events_output.exists()


def _fake_context(day):
    return type(
        "Context",
        (),
        {
            "to_dict": lambda self: {
                "day": day.isoformat(),
                "available_at": f"{day.isoformat()}T00:00:00+00:00",
                "raw_rows": 10,
                "causal": False,
            }
        },
    )()


def test_narrow_daily_context_rebuild_preserves_existing_days(tmp_path, monkeypatch):
    """Regression: a one-day rebuild used to truncate the file to one row."""
    context_output = tmp_path / "gdelt_daily_context.parquet"
    pd.DataFrame(
        {
            "day": ["2025-01-05", "2025-01-06", "2025-01-08"],
            "raw_rows": [1, 2, 3],
        }
    ).to_parquet(context_output, index=False)
    monkeypatch.setattr(builder, "fetch_gdelt_daily_context", _fake_context)
    monkeypatch.setattr(
        builder,
        "ensure_forexfactory_calendar_months",
        lambda start, end: {"missing": 0, "fetched": 0, "failed": 0},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_historical_fundamental.py",
            "--start",
            "2025-01-06",
            "--end",
            "2025-01-06",
            "--output",
            str(tmp_path / "news.parquet"),
            "--calendar-source",
            "none",
            "--breaking-source",
            "gdelt_daily_context",
            "--gdelt-daily-context-output",
            str(context_output),
        ],
    )

    builder.main()

    context = pd.read_parquet(context_output)
    assert context["day"].tolist() == ["2025-01-05", "2025-01-06", "2025-01-08"]
    assert int(context.loc[context["day"] == "2025-01-06", "raw_rows"].iloc[0]) == 10
    assert int(context.loc[context["day"] == "2025-01-05", "raw_rows"].iloc[0]) == 1
