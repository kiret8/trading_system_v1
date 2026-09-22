from __future__ import annotations

from pathlib import Path
import pandas as pd


def _prep_ts(df: pd.DataFrame, timestamp_col: str = "timestamp") -> pd.DataFrame:
    x = df.copy()
    if timestamp_col not in x.columns:
        raise ValueError(f"Missing timestamp column: {timestamp_col}")
    x[timestamp_col] = pd.to_datetime(x[timestamp_col], utc=True, errors="raise")
    return x.sort_values(timestamp_col).drop_duplicates(timestamp_col, keep="last").reset_index(drop=True)


def _prefix_nonkey(df: pd.DataFrame, prefix: str, keys: set[str]) -> pd.DataFrame:
    out = df.copy()
    rename = {c: f"{prefix}{c}" for c in out.columns if c not in keys}
    return out.rename(columns=rename)


def merge_bar_features(base: pd.DataFrame, features: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    """Merge one-to-one bar features on timestamp without leaking future rows."""
    x = _prep_ts(base)
    for prefix, feat in features:
        if feat is None or feat.empty:
            continue
        f = _prep_ts(feat)
        f = _prefix_nonkey(f, prefix, {"timestamp"})
        x = x.merge(f, on="timestamp", how="left", sort=False)
    return x


def event_flags(events: pd.DataFrame, *, prefix: str = "event_") -> pd.DataFrame:
    """Turn sparse event parquet into causal exact-timestamp flags/evidence."""
    if events is None or events.empty:
        return pd.DataFrame(columns=["timestamp"])
    x = _prep_ts(events)
    rows: list[dict] = []
    for ts, g in x.groupby("timestamp", sort=True):
        row: dict = {"timestamp": ts}
        if "event" in g.columns:
            ev = g["event"].astype(str).str.upper()
            for name in sorted(ev.dropna().unique()):
                key = "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")
                row[f"{prefix}{key}"] = True
        if "direction" in g.columns:
            dirs = set(g["direction"].dropna().astype(str).str.lower())
            row[f"{prefix}bullish"] = "bullish" in dirs
            row[f"{prefix}bearish"] = "bearish" in dirs
        if "strength" in g.columns:
            vals = g["strength"].dropna().astype(str).str.lower()
            row[f"{prefix}strong"] = (vals == "strong").any()
        rows.append(row)
    return pd.DataFrame(rows)


def load_existing_feature_layers(
    data_dir: Path,
    timeframe: str,
    *,
    include_smc: bool = True,
    include_structure: bool = True,
    include_price_action: bool = True,
    include_volume: bool = True,
    include_market_profile: bool = True,
    include_flow: bool = True,
    include_mtf: bool = True,
) -> dict[str, pd.DataFrame]:
    """Load V32 parquet feature layers using the established directory layout."""
    root = Path(data_dir)
    out: dict[str, pd.DataFrame] = {}
    mapping = []
    if include_smc:
        mapping.append(("smc", root / "smc" / f"XAUUSD_{timeframe}_smc.parquet", "smc_"))
    if include_structure:
        mapping.append(("structure", root / "structure" / f"XAUUSD_{timeframe}_structure.parquet", "structure_"))
    if include_price_action:
        mapping.append(("price_action", root / "price_action" / f"XAUUSD_{timeframe}_price_action.parquet", "pa_"))
    if include_volume:
        mapping.append(("volume", root / "volume" / f"XAUUSD_{timeframe}_volume.parquet", "volume_"))
    if include_market_profile:
        mapping.append(("market_profile", root / "market_profile" / f"XAUUSD_{timeframe}_market_profile.parquet", "profile_"))
    if include_flow:
        mapping.append(("flow", root / "flow" / f"XAUUSD_{timeframe}_flow_context.parquet", "flow_"))
    if include_mtf:
        mapping.append(("mtf_context", root / "mtf_context" / f"XAUUSD_{timeframe}_mtf_context.parquet", "mtf_"))

    for name, path, prefix in mapping:
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        # Sparse event layers need flags; dense bar layers merge directly.
        if name in {"smc", "structure"} and "event" in df.columns:
            out[name] = event_flags(df, prefix=prefix + "event_")
            # Preserve a directional event projection for strategy confirmation.
            ev = _prep_ts(df)
            if "direction" in ev.columns:
                for d in ("bullish", "bearish"):
                    tmp = ev.assign(_flag=ev["direction"].astype(str).str.lower().eq(d)).groupby("timestamp")["_flag"].any()
                    out[name][prefix + d] = out[name]["timestamp"].map(tmp).fillna(False).astype(bool)
        else:
            out[name] = _prep_ts(df)
    return out


def build_enriched_frame(raw: pd.DataFrame, layers: dict[str, pd.DataFrame]) -> pd.DataFrame:
    pairs: list[tuple[str, pd.DataFrame]] = []
    for name, df in layers.items():
        if df is None or df.empty:
            continue
        if "timestamp" not in df.columns:
            continue
        pairs.append((name + "_", df))
    return merge_bar_features(raw, pairs)


def normalize_zone_table(zones: pd.DataFrame) -> pd.DataFrame:
    """Normalize V10-V13 zone output naming for lifecycle code."""
    if zones is None or zones.empty:
        return pd.DataFrame()
    z = zones.copy()
    if "timestamp" not in z.columns:
        for candidate in ("created_at", "origin_timestamp"):
            if candidate in z.columns:
                z["timestamp"] = pd.to_datetime(z[candidate], utc=True, errors="raise")
                break
    if "timestamp" not in z.columns:
        raise ValueError("Supply/demand zone table needs timestamp/created_at/origin_timestamp")
    z["timestamp"] = pd.to_datetime(z["timestamp"], utc=True, errors="raise")
    if "zone_type" not in z.columns and "type" in z.columns:
        z["zone_type"] = z["type"]
    return z.sort_values("timestamp").reset_index(drop=True)
