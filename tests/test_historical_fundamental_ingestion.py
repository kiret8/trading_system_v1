from datetime import date, datetime, timezone
from io import BytesIO
from urllib.error import HTTPError
import zipfile

import pandas as pd
import pytest

from trading_system.fundamental.providers import (
    GDELT_EXPORT_COLUMNS_58,
    GDELT_EXPORT_COLUMNS_61,
    fetch_gdelt_daily_context,
    gdelt_breaking_events_from_candidates,
    gdelt_candidate_rows,
    month_keys,
    parse_gdelt_dateadded,
    read_gdelt_export_frame,
)


def _payload(
    columns,
    *,
    event_id="123",
    dateadded="20250106123000",
    sources="2",
    articles="2",
):
    row = [""] * len(columns)
    values = {
        "GlobalEventID": event_id,
        "EventRootCode": "19",
        "NumSources": sources,
        "NumArticles": articles,
        "DATEADDED": dateadded,
        "SOURCEURL": "https://example.test/story",
        "Actor1Name": "UNITED STATES",
        "Actor2Name": "POLICE",
    }
    for name, value in values.items():
        row[columns.index(name)] = value
    return "\t".join(row) + "\n"


def _zip_payload(columns, **kwargs):
    raw = _payload(columns, **kwargs).encode()
    out = BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("sample.export.CSV", raw)
    return out.getvalue()


def test_gdelt_intraday_schema_and_causal_timestamp():
    payload = _zip_payload(
        GDELT_EXPORT_COLUMNS_61,
        event_id="evt-1",
        dateadded="20250106123000",
    )
    frame, diag = read_gdelt_export_frame(payload)
    assert diag["field_count"] == 61
    assert len(frame) == 1
    assert GDELT_EXPORT_COLUMNS_61.index("EventRootCode") == 28
    assert GDELT_EXPORT_COLUMNS_61.index("NumSources") == 32
    assert GDELT_EXPORT_COLUMNS_61.index("NumArticles") == 33
    assert GDELT_EXPORT_COLUMNS_61.index("DATEADDED") == 59
    assert GDELT_EXPORT_COLUMNS_61.index("SOURCEURL") == 60

    candidates = gdelt_candidate_rows(frame)
    events = gdelt_breaking_events_from_candidates(candidates)
    assert len(events) == 1
    assert events[0].published_at == datetime(2025, 1, 6, 12, 30, tzinfo=timezone.utc)
    assert events[0].scheduled is False
    assert events[0].importance_stars is None
    assert events[0].currency is None


def test_gdelt_duplicate_event_keeps_earliest_timestamp_and_max_counts():
    first = _payload(
        GDELT_EXPORT_COLUMNS_61,
        event_id="evt-1",
        dateadded="20250106120000",
        sources="2",
        articles="2",
    )
    second = _payload(
        GDELT_EXPORT_COLUMNS_61,
        event_id="evt-1",
        dateadded="20250106121500",
        sources="5",
        articles="7",
    )
    frame, _ = read_gdelt_export_frame((first + second).encode())
    candidates = gdelt_candidate_rows(frame)
    events = gdelt_breaking_events_from_candidates(candidates)
    assert len(events) == 1
    assert events[0].published_at == datetime(2025, 1, 6, 12, 0, tzinfo=timezone.utc)
    assert "sources=5" in events[0].summary
    assert "articles=7" in events[0].summary


def test_gdelt_daily_date_only_never_becomes_midnight_timestamp():
    payload = _payload(
        GDELT_EXPORT_COLUMNS_58,
        event_id="daily-1",
        dateadded="20250106",
    ).encode()
    frame, diag = read_gdelt_export_frame(payload)
    assert diag["field_count"] == 58
    candidates = gdelt_candidate_rows(frame)
    assert len(candidates) == 1
    assert parse_gdelt_dateadded("20250106") is None
    with pytest.raises(RuntimeError, match="date-only DATEADDED"):
        gdelt_breaking_events_from_candidates(candidates)


def test_gdelt_relevance_differentiates_local_and_major_geopolitical_context():
    candidates = pd.DataFrame([
        {
            "GlobalEventID": "local",
            "EventRootCode": "18",
            "NumSources": 8,
            "NumArticles": 20,
            "DATEADDED": "20250106120000",
            "SOURCEURL": "https://example.test/local",
            "Actor1Name": "MILITARY",
            "Actor1Code": "",
            "Actor2Name": "MILITANT",
            "Actor2Code": "",
        },
        {
            "GlobalEventID": "major",
            "EventRootCode": "19",
            "NumSources": 8,
            "NumArticles": 20,
            "DATEADDED": "20250106121500",
            "SOURCEURL": "https://example.test/major",
            "Actor1Name": "IRAN",
            "Actor1Code": "",
            "Actor2Name": "UNITED STATES",
            "Actor2Code": "",
        },
    ])
    events = gdelt_breaking_events_from_candidates(candidates)
    assert len(events) == 2
    local, major = events
    assert major.gold_relevance > local.gold_relevance
    assert major.usd_relevance > local.usd_relevance
    assert major.topics != local.topics


def test_month_keys_cover_each_touched_month():
    assert month_keys(date(2024, 12, 5), date(2025, 2, 3)) == [
        "2024-12",
        "2025-01",
        "2025-02",
    ]



def test_gdelt_daily_context_has_next_day_causal_availability():
    from trading_system.fundamental.providers import GdeltDailyContext

    context = GdeltDailyContext(
        day=date(2025, 1, 6),
        raw_rows=100,
        candidate_rows=10,
        top_roots=(("19", 10),),
        max_num_sources=5,
        max_num_articles=10,
        dateadded_width=8,
        dateadded_intraday=False,
    )
    assert context.available_at == datetime(2025, 1, 7, 0, 0, tzinfo=timezone.utc)
    assert context.candidate_ratio == 0.1
    assert context.to_dict()["availability_lag_hours"] == 24



def test_gdelt_intraday_retries_a_failed_slot(monkeypatch):
    import trading_system.fundamental.providers as providers

    slot = datetime(2026, 5, 9, 12, 0, tzinfo=timezone.utc)
    frame, _ = read_gdelt_export_frame(
        _zip_payload(
            GDELT_EXPORT_COLUMNS_61,
            event_id="retry-1",
            dateadded="20260509120000",
        )
    )

    attempts = {"count": 0}

    def flaky_download(url, cache_path, *, timeout):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise TimeoutError("temporary GDELT timeout")
        return _zip_payload(
            GDELT_EXPORT_COLUMNS_61,
            event_id="retry-1",
            dateadded="20260509120000",
        )

    monkeypatch.setattr(
        providers,
        "gdelt_intraday_slot_times",
        lambda day: [slot],
    )
    monkeypatch.setattr(providers, "_gdelt_download", flaky_download)
    monkeypatch.setattr(
        providers,
        "read_gdelt_export_frame",
        lambda payload: (frame, {"field_count": 61}),
    )

    combined, diagnostics = providers._fetch_gdelt_intraday_frame_day(
        date(2026, 5, 9),
        max_workers=1,
        cache_dir=None,
    )

    assert len(combined) == 1
    assert attempts["count"] == 2
    assert diagnostics["slots_requested"] == 1
    assert diagnostics["slots_loaded"] == 1
    assert diagnostics["slots_failed"] == 0
    assert diagnostics["slot_retries_max"] == 3

def test_gdelt_daily_context_falls_back_to_intraday_on_404(monkeypatch):
    import trading_system.fundamental.providers as providers

    intraday_frame, _ = read_gdelt_export_frame(
        _zip_payload(
            GDELT_EXPORT_COLUMNS_61,
            event_id="fallback-1",
            dateadded="20250614123000",
        )
    )

    def missing_daily(*args, **kwargs):
        raise HTTPError(
            url="https://example.test/20250614.export.CSV.zip",
            code=404,
            msg="Not Found",
            hdrs=None,
            fp=None,
        )

    monkeypatch.setattr(providers, "_gdelt_download", missing_daily)
    monkeypatch.setattr(
        providers,
        "_fetch_gdelt_intraday_frame_day",
        lambda day, **kwargs: (
            intraday_frame,
            {"slots_requested": 96, "slots_loaded": 96, "slots_failed": 0},
        ),
    )

    context = fetch_gdelt_daily_context(date(2025, 6, 14), max_workers=6)

    assert context.source_kind == "intraday_fallback"
    assert context.causal is False
    assert context.available_at == datetime(2025, 6, 15, 0, 0, tzinfo=timezone.utc)
    assert context.dateadded_intraday is True
    assert context.raw_rows == 1
    assert context.candidate_rows == 1
