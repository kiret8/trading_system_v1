from __future__ import annotations

from pathlib import Path
import pandas as pd


def normalize_event_frame(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["published_at"] = pd.to_datetime(x["published_at"], utc=True, errors="raise")
    x["event_at"] = pd.to_datetime(x.get("event_at"), utc=True, errors="coerce")
    if "topics" not in x.columns:
        x["topics"] = [[] for _ in range(len(x))]
    return x.sort_values("published_at").drop_duplicates("event_id").reset_index(drop=True)


def save_events(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalize_event_frame(df).to_parquet(path, index=False)
    return path
