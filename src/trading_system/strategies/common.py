from __future__ import annotations

import numpy as np
import pandas as pd


def prepare_bars(df: pd.DataFrame) -> pd.DataFrame:
    required = {"timestamp", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    x = df.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    if "is_complete" in x.columns:
        x = x[x["is_complete"].fillna(False)]
    return x.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)


def latest_event_by_time(events: pd.DataFrame, key_cols: list[str] | None = None) -> pd.DataFrame:
    if events.empty:
        return events.copy()
    x = events.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    sort_cols = ["timestamp", *(key_cols or [])]
    return x.sort_values(sort_cols).drop_duplicates("timestamp", keep="last").reset_index(drop=True)


def asof_join(base: pd.DataFrame, extra: pd.DataFrame, *, columns: list[str] | None = None, prefix: str = "") -> pd.DataFrame:
    if extra.empty:
        return base
    x = extra.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    cols = columns or [c for c in x.columns if c != "timestamp" and c not in base.columns]
    if not cols:
        return base
    rename = {c: f"{prefix}{c}" for c in cols if prefix}
    right = x[["timestamp", *cols]].rename(columns=rename).sort_values("timestamp")
    return pd.merge_asof(base.sort_values("timestamp"), right, on="timestamp", direction="backward", allow_exact_matches=True)


def empty_candidates() -> pd.DataFrame:
    return pd.DataFrame(columns=[
        "timestamp", "strategy_id", "direction", "candidate", "trigger_ready",
        "primary_evidence", "evidence_strength", "notes"
    ])


def candidate_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return empty_candidates()
    out = pd.DataFrame(rows)
    for c in empty_candidates().columns:
        if c not in out.columns:
            out[c] = np.nan
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="raise")
    return out[empty_candidates().columns].sort_values("timestamp").reset_index(drop=True)
