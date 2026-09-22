from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TICK_FLAG_BUY = 32
TICK_FLAG_SELL = 64


def classify_tick_flow(ticks: pd.DataFrame) -> pd.DataFrame:
    required = {"timestamp", "flags"}
    missing = required - set(ticks.columns)
    if missing:
        raise ValueError(f"Missing tick columns: {sorted(missing)}")
    x = ticks.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    flags = pd.to_numeric(x["flags"], errors="coerce").fillna(0).astype("int64")
    buy = (flags & TICK_FLAG_BUY) != 0
    sell = (flags & TICK_FLAG_SELL) != 0
    volume_col = "volume_real" if "volume_real" in x.columns else "volume"
    volume = pd.to_numeric(x.get(volume_col, 0.0), errors="coerce").fillna(0.0)
    x["flow_volume"] = volume.astype(float)
    x["flow_class"] = np.select([buy & ~sell, sell & ~buy], ["buy", "sell"], default="ambiguous")
    x["signed_delta"] = np.where(buy & ~sell, x["flow_volume"], np.where(sell & ~buy, -x["flow_volume"], 0.0))
    x["verified_flow"] = buy ^ sell
    return x.sort_values("timestamp").reset_index(drop=True)


def build_cvd_bars(ticks: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """Aggregate explicit MT5 buy/sell tick flow into bar-aligned CVD features."""
    b = bars[["timestamp"]].copy()
    b["timestamp"] = pd.to_datetime(b["timestamp"], utc=True, errors="raise")
    b = b.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    empty_cols = ["delta", "buy_volume", "sell_volume", "verified_tick_count", "ambiguous_tick_count", "flow_coverage"]
    if ticks.empty:
        out = b.copy()
        for c in empty_cols:
            out[c] = np.nan if c == "flow_coverage" else 0
        out["cvd"] = np.nan
        out["cvd_status"] = "UNAVAILABLE"
        return out

    t = classify_tick_flow(ticks)
    bar_idx = pd.Index(b["timestamp"])
    pos = bar_idx.searchsorted(t["timestamp"], side="right") - 1
    valid = (pos >= 0) & (pos < len(b))
    t = t.loc[valid].copy()
    t["bar_pos"] = pos[valid]
    if t.empty:
        out = b.copy()
        for c in empty_cols:
            out[c] = np.nan if c == "flow_coverage" else 0
        out["cvd"] = np.nan
        out["cvd_status"] = "UNAVAILABLE"
        return out

    def sell_volume(s: pd.Series) -> float:
        return float(-s[s < 0].sum())

    grouped = t.groupby("bar_pos", sort=True).agg(
        delta=("signed_delta", "sum"),
        buy_volume=("signed_delta", lambda s: float(s[s > 0].sum())),
        sell_volume=("signed_delta", sell_volume),
        verified_tick_count=("verified_flow", "sum"),
        total_tick_count=("verified_flow", "size"),
        ambiguous_tick_count=("flow_class", lambda s: int((s == "ambiguous").sum())),
    ).reset_index()
    grouped["flow_coverage"] = np.where(
        grouped["total_tick_count"] > 0,
        grouped["verified_tick_count"] / grouped["total_tick_count"],
        np.nan,
    )

    out = b.copy()
    out["delta"] = 0.0
    out["buy_volume"] = 0.0
    out["sell_volume"] = 0.0
    out["verified_tick_count"] = 0
    out["ambiguous_tick_count"] = 0
    out["flow_coverage"] = np.nan
    idx = grouped["bar_pos"].to_numpy(dtype=int)
    for col in ["delta", "buy_volume", "sell_volume", "verified_tick_count", "ambiguous_tick_count", "flow_coverage"]:
        out.loc[idx, col] = grouped[col].to_numpy()
    out["cvd"] = out["delta"].cumsum()
    out["cvd_status"] = np.select(
        [out["flow_coverage"] >= 0.8, out["verified_tick_count"] > 0],
        ["VERIFIED", "PARTIAL"],
        default="UNAVAILABLE",
    )
    return out



def build_tick_flow_proxy(ticks: pd.DataFrame, price_col: str = "auto") -> pd.DataFrame:
    """Build a clearly-labeled tick-direction flow proxy when BUY/SELL flags are unavailable.

    This is NOT true CVD. Direction is inferred from successive traded/quote prices
    (Last when available, otherwise mid-price). Weight is real tick volume when
    positive; otherwise one per directional tick. The output is explicitly marked
    PROXY so downstream logic cannot mistake it for verified aggressor flow.
    """
    required = {"timestamp"}
    missing = required - set(ticks.columns)
    if missing:
        raise ValueError(f"Missing tick columns: {sorted(missing)}")
    x = ticks.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    x = x.sort_values("timestamp").reset_index(drop=True)

    if price_col == "auto":
        if "last" in x.columns and pd.to_numeric(x["last"], errors="coerce").fillna(0).ne(0).any():
            px = pd.to_numeric(x["last"], errors="coerce")
            source = "last"
        elif {"bid", "ask"}.issubset(x.columns):
            bid = pd.to_numeric(x["bid"], errors="coerce")
            ask = pd.to_numeric(x["ask"], errors="coerce")
            px = (bid + ask) / 2.0
            source = "mid"
        elif "bid" in x.columns:
            px = pd.to_numeric(x["bid"], errors="coerce")
            source = "bid"
        elif "ask" in x.columns:
            px = pd.to_numeric(x["ask"], errors="coerce")
            source = "ask"
        else:
            raise ValueError("Need last, bid, or ask price for flow proxy")
    else:
        if price_col not in x.columns:
            raise ValueError(f"Unknown price column: {price_col}")
        px = pd.to_numeric(x[price_col], errors="coerce")
        source = price_col

    x["proxy_price"] = px
    direction = np.sign(px.diff()).astype(float)
    direction.iloc[0] = 0.0
    usable_volume = pd.Series(np.nan, index=x.index, dtype=float)
    for col in ("volume_real", "volume"):
        if col in x.columns:
            candidate = pd.to_numeric(x[col], errors="coerce")
            candidate = candidate.where(candidate > 0)
            usable_volume = candidate
            break
    usable_volume = usable_volume.fillna(1.0)

    x["proxy_direction"] = direction
    x["proxy_weight"] = usable_volume
    x["proxy_delta"] = direction * usable_volume
    x["proxy_up_ticks"] = (direction > 0).astype(int)
    x["proxy_down_ticks"] = (direction < 0).astype(int)
    x["proxy_ambiguous_ticks"] = (direction == 0).astype(int)
    x["flow_method"] = f"tick_direction_{source}"
    x["flow_status"] = "PROXY"
    x["flow_verified"] = False
    return x[[
        "timestamp", "proxy_price", "proxy_direction", "proxy_weight", "proxy_delta",
        "proxy_up_ticks", "proxy_down_ticks", "proxy_ambiguous_ticks",
        "flow_method", "flow_status", "flow_verified"
    ]]


def build_proxy_flow_bars(ticks: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """Align the tick-direction proxy to bars and compute cumulative proxy flow."""
    b = bars[["timestamp"]].copy()
    b["timestamp"] = pd.to_datetime(b["timestamp"], utc=True, errors="raise")
    b = b.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    out = b.copy()
    for c in ["proxy_delta", "proxy_up_ticks", "proxy_down_ticks", "proxy_ambiguous_ticks"]:
        out[c] = 0.0 if c == "proxy_delta" else 0
    out["proxy_flow"] = 0.0
    out["flow_method"] = "tick_direction_proxy"
    out["flow_status"] = "UNAVAILABLE"
    out["flow_verified"] = False
    if ticks.empty:
        out["flow_status"] = "UNAVAILABLE"
        return out
    t = build_tick_flow_proxy(ticks)
    pos = pd.Index(out["timestamp"]).searchsorted(t["timestamp"], side="right") - 1
    valid = (pos >= 0) & (pos < len(out))
    t = t.loc[valid].copy()
    if t.empty:
        return out
    t["bar_pos"] = pos[valid]
    g = t.groupby("bar_pos", sort=True).agg(
        proxy_delta=("proxy_delta", "sum"),
        proxy_up_ticks=("proxy_up_ticks", "sum"),
        proxy_down_ticks=("proxy_down_ticks", "sum"),
        proxy_ambiguous_ticks=("proxy_ambiguous_ticks", "sum"),
    ).reset_index()
    idx = g["bar_pos"].to_numpy(dtype=int)
    for c in ["proxy_delta", "proxy_up_ticks", "proxy_down_ticks", "proxy_ambiguous_ticks"]:
        out.loc[idx, c] = g[c].to_numpy()
    out["proxy_flow"] = out["proxy_delta"].cumsum()
    out.loc[idx, "flow_status"] = "PROXY"
    return out

def add_cvd_features(df: pd.DataFrame, lookback: int = 10) -> pd.DataFrame:
    x = df.copy()
    d = pd.to_numeric(x["delta"], errors="coerce").fillna(0.0)
    mean = d.rolling(lookback, min_periods=lookback).mean()
    std = d.rolling(lookback, min_periods=lookback).std(ddof=0).replace(0, np.nan)
    x["delta_zscore"] = (d - mean) / std
    cvd = pd.to_numeric(x["cvd"], errors="coerce")
    x["cvd_slope"] = cvd.diff(lookback) / max(lookback, 1)
    verified = x["flow_coverage"].fillna(0.0) >= 0.5
    x["positive_delta_imbalance"] = (x["delta_zscore"] >= 2.0) & verified
    x["negative_delta_imbalance"] = (x["delta_zscore"] <= -2.0) & verified
    x["cvd_data_verified"] = x["cvd_status"].eq("VERIFIED")
    return x


def main() -> None:
    parser = argparse.ArgumentParser(description="Build bar-aligned CVD from MT5 tick data.")
    parser.add_argument("--ticks", type=Path, required=True)
    parser.add_argument("--bars", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = add_cvd_features(build_cvd_bars(pd.read_parquet(args.ticks), pd.read_parquet(args.bars)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False)
    print(f"CVD_ROWS={len(result):,} -> {args.output.resolve()}")


if __name__ == "__main__":
    main()
