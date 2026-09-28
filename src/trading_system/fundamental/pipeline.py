from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from .macro_state import build_macro_state
from .providers import env_api_keys, fetch_alpha_vantage_news, fetch_trading_economics_calendar
from .schema import NewsEvent


def events_to_frame(events: list[NewsEvent]) -> pd.DataFrame:
    cols = [
        "event_id", "published_at", "event_at", "source", "title", "event_type", "currency", "impact", "scheduled",
        "importance_stars", "usd_relevance", "gold_relevance", "gold_bias", "usd_bias", "confidence", "topics", "summary", "source_url", "actual", "forecast", "previous",
    ]
    if not events:
        return pd.DataFrame(columns=cols)
    rows = [e.to_dict() for e in events]
    df = pd.DataFrame(rows)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    df["event_at"] = pd.to_datetime(df["event_at"], utc=True, errors="coerce")
    return df.sort_values("published_at").drop_duplicates("event_id").reset_index(drop=True)


def fetch_all(*, alpha_key: str | None, te_key: str | None, limit: int = 100) -> pd.DataFrame:
    events: list[NewsEvent] = []
    if alpha_key:
        events.extend(fetch_alpha_vantage_news(api_key=alpha_key, limit=limit))
    if te_key:
        events.extend(fetch_trading_economics_calendar(api_key=te_key))
    return events_to_frame(events)


def build_snapshot(events: pd.DataFrame, timestamp: pd.Timestamp) -> pd.DataFrame:
    state = build_macro_state(events, timestamp)
    active_locks = 0
    if not events.empty:
        e = events.copy()
        e["event_at"] = pd.to_datetime(e["event_at"], utc=True, errors="coerce")
        now = timestamp.tz_convert("UTC")
        for row in e.itertuples(index=False):
            if pd.isna(row.event_at):
                continue
            from .rules import evaluate_news_lock
            lock = evaluate_news_lock(
                now.to_pydatetime(),
                event_time=row.event_at.to_pydatetime(),
                impact=row.impact,
                scheduled=bool(row.scheduled),
                importance_stars=int(row.importance_stars) if pd.notna(row.importance_stars) else None,
                relevance=float(max(row.usd_relevance, row.gold_relevance)),
                currency=getattr(row, "currency", None),
            )
            active_locks += int(lock.blocked)
    return pd.DataFrame([{
        "timestamp": timestamp,
        "usd_bias": state.usd_bias,
        "gold_bias": state.gold_bias,
        "geopolitical_risk": state.geopolitical_risk,
        "inflation_pressure": state.inflation_pressure,
        "monetary_policy_bias": state.monetary_policy_bias,
        "energy_pressure": state.energy_pressure,
        "macro_confidence": state.macro_confidence,
        "active_high_impact_events": state.active_high_impact_events,
        "news_lock_active": active_locks > 0,
        "news_lock_count": active_locks,
        "macro_conflict": state.conflict,
    }])


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and normalize scheduled + breaking macro/news events.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/fundamental"))
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--timestamp", type=str, help="Optional ISO UTC timestamp for a deterministic snapshot")
    args = parser.parse_args()
    keys = env_api_keys()
    if not keys["alpha_vantage"] and not keys["trading_economics"]:
        print("NO_API_KEYS: set ALPHAVANTAGE_API_KEY and/or TRADINGECONOMICS_API_KEY")
        return
    events = fetch_all(alpha_key=keys["alpha_vantage"] or None, te_key=keys["trading_economics"] or None, limit=args.limit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    event_path = args.output_dir / "news_events.parquet"
    events.to_parquet(event_path, index=False)
    timestamp = pd.Timestamp(args.timestamp, tz="UTC") if args.timestamp else pd.Timestamp.now(tz="UTC")
    snapshot = build_snapshot(events, timestamp)
    snapshot_path = args.output_dir / "macro_state.parquet"
    snapshot.to_parquet(snapshot_path, index=False)
    print(f"EVENTS: {len(events):,} -> {event_path.resolve()}")
    print(f"MACRO_STATE: {len(snapshot):,} -> {snapshot_path.resolve()}")


if __name__ == "__main__":
    main()
