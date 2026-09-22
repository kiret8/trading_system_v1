from __future__ import annotations

import hashlib
import pandas as pd

def as_bool(v, default=False):
    if v is None or v is pd.NA:
        return default
    try:
        if pd.isna(v):
            return default
    except Exception:
        pass
    return bool(v)

REQUIRED = {"timestamp", "open", "high", "low", "close"}

def prep(df: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Missing OHLC columns: {sorted(missing)}")
    x=df.copy()
    x["timestamp"]=pd.to_datetime(x["timestamp"],utc=True,errors="raise")
    if "is_complete" in x.columns:
        x=x[x["is_complete"].fillna(False)]
    return x.sort_values("timestamp").drop_duplicates("timestamp",keep="last").reset_index(drop=True)

def make_setup_id(strategy: str, direction: str, ts, reference: str) -> str:
    raw=f"{strategy}|{direction}|{pd.Timestamp(ts).isoformat()}|{reference}"
    return f"{strategy[:4].upper()}_{hashlib.sha1(raw.encode()).hexdigest()[:12]}"


def direction_from_ohlc(row: pd.Series, min_body_frac: float = 0.55) -> str | None:
    rng=float(row.high)-float(row.low)
    if rng <= 0: return None
    body=abs(float(row.close)-float(row.open))
    if body/rng < min_body_frac: return None
    if float(row.close)>float(row.open): return "bullish"
    if float(row.close)<float(row.open): return "bearish"
    return None

def row_at_or_after(df: pd.DataFrame, ts) -> pd.Series | None:
    if df.empty: return None
    pos=df["timestamp"].searchsorted(pd.Timestamp(ts),side="left")
    if pos>=len(df): return None
    return df.iloc[int(pos)]
