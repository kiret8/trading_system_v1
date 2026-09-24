from __future__ import annotations

import argparse
import io
import json
import zipfile
from datetime import datetime
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd


GDELT_COLUMNS = [
    "GlobalEventID", "SQLDATE", "MonthYear", "Year", "FractionDate",
    "Actor1Code", "Actor1Name", "Actor1CountryCode", "Actor1KnownGroupCode",
    "Actor1EthnicCode", "Actor1Religion1Code", "Actor1Religion2Code",
    "Actor1Type1Code", "Actor1Type2Code", "Actor1Type3Code",
    "Actor2Code", "Actor2Name", "Actor2CountryCode", "Actor2KnownGroupCode",
    "Actor2EthnicCode", "Actor2Religion1Code", "Actor2Religion2Code",
    "Actor2Type1Code", "Actor2Type2Code", "Actor2Type3Code",
    "IsRootEvent", "EventCode", "EventBaseCode", "EventRootCode",
    "QuadClass", "GoldsteinScale", "NumMentions", "NumSources", "NumArticles",
    "AvgTone", "Actor1Geo_Type", "Actor1Geo_FullName",
    "Actor1Geo_CountryCode", "Actor1Geo_ADM1Code", "Actor1Geo_ADM2Code",
    "Actor1Geo_Lat", "Actor1Geo_Long", "Actor1Geo_FeatureID",
    "Actor2Geo_Type", "Actor2Geo_FullName", "Actor2Geo_CountryCode",
    "Actor2Geo_ADM1Code", "Actor2Geo_ADM2Code", "Actor2Geo_Lat",
    "Actor2Geo_Long", "Actor2Geo_FeatureID", "ActionGeo_Type",
    "ActionGeo_FullName", "ActionGeo_CountryCode", "ActionGeo_ADM1Code",
    "ActionGeo_ADM2Code", "ActionGeo_Lat", "ActionGeo_Long",
    "ActionGeo_FeatureID", "DATEADDED", "SOURCEURL",
]


def _get(url: str, timeout: int = 30) -> bytes:
    req = Request(url, headers={"User-Agent": "trading-system/0.1 diagnostic"})
    with urlopen(req, timeout=timeout) as response:
        body = response.read()
        print(f"HTTP_STATUS={getattr(response, 'status', 'unknown')}")
        print(f"CONTENT_TYPE={response.headers.get('Content-Type', '')}")
        print(f"BYTES={len(body):,}")
        return body


def diagnose_financecalendar(start: str, end: str) -> None:
    print("\n=== FINANCECALENDAR ===")
    url = "https://www.financecalendar.com/wp-json/fc/v1/calendar?" + urlencode({
        "from": start,
        "to": end,
        "limit": 500,
    })
    print(f"URL={url}")
    try:
        body = _get(url)
        text = body.decode("utf-8", errors="replace")
        print("BODY_PREFIX=" + text[:1000].replace("\n", " "))
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            print(f"JSON_ERROR={exc}")
            return
        print(f"TOP_LEVEL_TYPE={type(payload).__name__}")
        if isinstance(payload, dict):
            print(f"TOP_LEVEL_KEYS={sorted(payload.keys())}")
            items = payload.get("events") or payload.get("data") or payload.get("calendar") or []
        else:
            items = payload
        print(f"RAW_ITEMS={len(items) if isinstance(items, list) else 'not-a-list'}")
        if isinstance(items, list) and items:
            print("FIRST_ITEM=" + json.dumps(items[0], default=str, ensure_ascii=False))
    except Exception as exc:
        print(f"ERROR={type(exc).__name__}: {exc}")


def diagnose_gdelt(day: str) -> None:
    print("\n=== GDELT ===")
    url = f"https://data.gdeltproject.org/events/{day.replace('-', '')}.export.CSV.zip"
    print(f"URL={url}")
    try:
        body = _get(url, timeout=60)
        with zipfile.ZipFile(io.BytesIO(body)) as zf:
            names = zf.namelist()
            print(f"ZIP_MEMBERS={names}")
            if not names:
                return
            with zf.open(names[0]) as fh:
                frame = pd.read_csv(
                    fh,
                    sep="\t",
                    header=None,
                    names=GDELT_COLUMNS,
                    dtype={"EventRootCode": "string"},
                    low_memory=False,
                )
        print(f"RAW_ROWS={len(frame):,}")
        print(f"DATEADDED_DTYPE={frame['DATEADDED'].dtype}")
        print("DATEADDED_RAW_SAMPLE=" + json.dumps(frame["DATEADDED"].head(5).tolist(), default=str))
        print("DATEADDED_RAW_TAIL=" + json.dumps(frame["DATEADDED"].tail(5).tolist(), default=str))

        print("ROOT_COUNTS=" + json.dumps(
            frame["EventRootCode"].astype("string").fillna("").value_counts().head(20).to_dict()
        ))
        roots = pd.to_numeric(frame["EventRootCode"], errors="coerce")
        roots = roots.dropna().astype(int).astype(str).str.zfill(2)
        print("NORMALIZED_ROOT_COUNTS=" + json.dumps(roots.value_counts().head(20).to_dict()))
        sources = pd.to_numeric(frame["NumSources"], errors="coerce").fillna(0)
        articles = pd.to_numeric(frame["NumArticles"], errors="coerce").fillna(0)
        high_mask = roots.isin({'13','14','15','16','17','18','19','20'})
        print(f"ROWS_ROOT_13_20={int(high_mask.sum()):,}")
        filtered = frame.loc[high_mask & (sources >= 2) & (articles >= 2)].copy()
        parsed = pd.to_datetime(
            pd.to_numeric(filtered["DATEADDED"], errors="coerce")
            .round()
            .astype("Int64")
            .astype("string"),
            format="%Y%m%d%H%M%S",
            utc=True,
            errors="coerce",
        )
        print(f"FILTERED_ROOT_SOURCES_ARTICLES={len(filtered):,}")
        print(f"DATEADDED_PARSED_NON_NULL={int(parsed.notna().sum()):,}")
        if parsed.notna().any():
            valid = parsed.dropna()
            print(f"DATEADDED_PARSED_MIN={valid.min()}")
            print(f"DATEADDED_PARSED_MAX={valid.max()}")
            print("DATEADDED_PARSED_SAMPLE=" + json.dumps(valid.head(5).astype(str).tolist()))

        print(f"ROWS_ROOT_13_20_SOURCES_GE_2={int((high_mask & (sources >= 2)).sum()):,}")
        print(f"ROWS_ROOT_13_20_SOURCES_GE_2_ARTICLES_GE_2={int((high_mask & (sources >= 2) & (articles >= 2)).sum()):,}")
    except Exception as exc:
        print(f"ERROR={type(exc).__name__}: {exc}")


def main() -> None:
    p = argparse.ArgumentParser(description="Raw-source diagnostics for V33.20 historical fundamental ingestion.")
    p.add_argument("--start", default="2025-01-06")
    p.add_argument("--end", default="2025-01-12")
    p.add_argument("--gdelt-day", default="2025-01-06")
    args = p.parse_args()
    diagnose_financecalendar(args.start, args.end)
    diagnose_gdelt(args.gdelt_day)


if __name__ == "__main__":
    main()
