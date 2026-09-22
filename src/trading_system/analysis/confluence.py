from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EVIDENCE_FAMILIES = (
    "context",
    "structure",
    "location",
    "trigger",
    "flow",
)

def _load(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "timestamp" not in df.columns:
        raise ValueError(f"Missing timestamp in {path}")
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="raise")
    return df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)


def _latest_asof(left: pd.DataFrame, right: pd.DataFrame, cols: list[str], prefix: str) -> pd.DataFrame:
    if right.empty:
        for c in cols:
            left[f"{prefix}{c}"] = np.nan
        return left
    r = right[["timestamp", *cols]].copy().sort_values("timestamp")
    rename = {c: f"{prefix}{c}" for c in cols}
    r = r.rename(columns=rename)
    return pd.merge_asof(left.sort_values("timestamp"), r, on="timestamp", direction="backward", allow_exact_matches=True)


def _rolling_smc_counts(base_ts: pd.Series, smc: pd.DataFrame, bars: int = 20) -> pd.DataFrame:
    out = pd.DataFrame(index=base_ts.index)
    if smc.empty:
        for c in ("smc_event_count_20", "smc_bullish_count_20", "smc_bearish_count_20"):
            out[c] = 0
        return out
    s = smc.copy()
    s["timestamp"] = pd.to_datetime(s["timestamp"], utc=True, errors="raise")
    s = s.sort_values("timestamp")
    # Time-based rolling is more appropriate across session breaks. Use the target
    # timeframe's median interval as the window size, falling back to 20 periods.
    if len(base_ts) >= 2:
        deltas = pd.Series(base_ts.sort_values().diff().dropna().dt.total_seconds())
        median_sec = float(deltas.median()) if not deltas.empty else 300.0
    else:
        median_sec = 300.0
    window = pd.Timedelta(seconds=max(median_sec * bars, 60.0))
    bull = (s["direction"] == "bullish").astype(int).set_axis(s["timestamp"])
    bear = (s["direction"] == "bearish").astype(int).set_axis(s["timestamp"])
    events = pd.Series(1, index=s["timestamp"])
    counts = pd.DataFrame({
        "smc_event_count_20": events.rolling(window).sum(),
        "smc_bullish_count_20": bull.rolling(window).sum(),
        "smc_bearish_count_20": bear.rolling(window).sum(),
    }).reset_index().rename(columns={"index": "timestamp"})
    return pd.merge_asof(base_ts.to_frame("timestamp").sort_values("timestamp"), counts.sort_values("timestamp"), on="timestamp", direction="backward").set_index(base_ts.index).fillna(0)


def _zone_features(base: pd.DataFrame, zones: pd.DataFrame) -> pd.DataFrame:
    out = base[["timestamp", "close"]].copy()
    if zones.empty:
        for c in ("latest_demand_proximal", "latest_supply_proximal", "demand_zone_active", "supply_zone_active", "nearest_zone_type", "nearest_zone_distance"):
            out[c] = np.nan
        return out
    z = zones.copy()
    z["created_at"] = pd.to_datetime(z["created_at"], utc=True, errors="raise")
    z = z.sort_values("created_at")
    demand = z[z["zone_type"] == "demand"][["created_at", "proximal", "distal", "fresh", "active"]].rename(columns={
        "created_at": "timestamp", "proximal": "latest_demand_proximal", "distal": "latest_demand_distal",
        "fresh": "latest_demand_fresh", "active": "latest_demand_active",
    })
    supply = z[z["zone_type"] == "supply"][["created_at", "proximal", "distal", "fresh", "active"]].rename(columns={
        "created_at": "timestamp", "proximal": "latest_supply_proximal", "distal": "latest_supply_distal",
        "fresh": "latest_supply_fresh", "active": "latest_supply_active",
    })
    out = pd.merge_asof(out.sort_values("timestamp"), demand.sort_values("timestamp"), on="timestamp", direction="backward")
    out = pd.merge_asof(out.sort_values("timestamp"), supply.sort_values("timestamp"), on="timestamp", direction="backward")
    out["demand_zone_active"] = out.get("latest_demand_active", pd.Series(False, index=out.index)).astype("boolean").fillna(False).astype(bool)
    out["supply_zone_active"] = out.get("latest_supply_active", pd.Series(False, index=out.index)).astype("boolean").fillna(False).astype(bool)
    demand_dist = (out["close"] - out["latest_demand_proximal"]).abs()
    supply_dist = (out["close"] - out["latest_supply_proximal"]).abs()
    choose_demand = demand_dist <= supply_dist
    out["nearest_zone_type"] = np.where(choose_demand, "demand", "supply")
    out["nearest_zone_distance"] = np.minimum(demand_dist, supply_dist)
    out.loc[demand_dist.isna() & supply_dist.isna(), ["nearest_zone_type", "nearest_zone_distance"]] = [np.nan, np.nan]
    return out


def build_confluence(
    base_path: Path,
    structure_path: Path,
    smc_path: Path,
    price_action_path: Path,
    supply_demand_path: Path,
    flow_path: Path,
    output_path: Path,
    trendline_path: Path | None = None,
    divergence_path: Path | None = None,
) -> Path:
    base = _load(base_path)
    structure = _load(structure_path) if structure_path.exists() else pd.DataFrame(columns=["timestamp"])
    smc = _load(smc_path) if smc_path.exists() else pd.DataFrame(columns=["timestamp"])
    pa = _load(price_action_path) if price_action_path.exists() else pd.DataFrame(columns=["timestamp"])
    sd = pd.read_parquet(supply_demand_path) if supply_demand_path.exists() else pd.DataFrame()
    flow = _load(flow_path) if flow_path.exists() else pd.DataFrame(columns=["timestamp"])
    trendlines = pd.read_parquet(trendline_path) if trendline_path is not None and trendline_path.exists() else pd.DataFrame()
    divergence = pd.read_parquet(divergence_path) if divergence_path is not None and divergence_path.exists() else pd.DataFrame()

    result = base[[c for c in ["timestamp", "open", "high", "low", "close", "is_complete"] if c in base.columns]].copy()
    result = result.sort_values("timestamp")

    if not structure.empty:
        structure = structure.sort_values("timestamp")
        result = pd.merge_asof(result, structure[[c for c in ["timestamp", "event", "direction", "level", "strength", "protected_high", "protected_low"] if c in structure.columns]].rename(columns={
            c: f"structure_{c}" for c in ["event", "direction", "level", "strength", "protected_high", "protected_low"] if c in structure.columns
        }), on="timestamp", direction="backward")
    if not smc.empty:
        result = pd.merge_asof(result, smc[[c for c in ["timestamp", "event", "direction", "level", "strength"] if c in smc.columns]].rename(columns={
            c: f"smc_latest_{c}" for c in ["event", "direction", "level", "strength"] if c in smc.columns
        }), on="timestamp", direction="backward")
    if not pa.empty:
        pa_cols = [c for c in ["timestamp", "bullish_rejection", "bearish_rejection", "strong_body", "engulfing_bullish", "engulfing_bearish", "close_location"] if c in pa.columns]
        result = result.merge(pa[pa_cols], on="timestamp", how="left", validate="one_to_one")
    if not flow.empty:
        flow_cols = [c for c in flow.columns if c != "timestamp"]
        result = result.merge(flow[["timestamp", *flow_cols]], on="timestamp", how="left", validate="one_to_one", suffixes=("", "_flow"))

    counts = _rolling_smc_counts(result["timestamp"], smc)
    result = result.join(counts[["smc_event_count_20", "smc_bullish_count_20", "smc_bearish_count_20"]])

    if not trendlines.empty:
        tl = trendlines.sort_values("timestamp")[[c for c in ["timestamp", "trendline_kind", "touches", "strength", "distance_to_line"] if c in trendlines.columns]].drop_duplicates("timestamp")
        result = pd.merge_asof(result.sort_values("timestamp"), tl.rename(columns={c: f"trendline_{c}" for c in tl.columns if c != "timestamp"}), on="timestamp", direction="backward")
    if not divergence.empty:
        dv = divergence.sort_values("timestamp")
        agg = dv.groupby("timestamp").agg(divergence_event_count=("kind", "count"), divergence_bullish=("kind", lambda s: int(s.isin(["regular_bullish", "hidden_bullish"]).any())), divergence_bearish=("kind", lambda s: int(s.isin(["regular_bearish", "hidden_bearish"]).any())), divergence_max_strength=("strength", "max")).reset_index()
        result = pd.merge_asof(result.sort_values("timestamp"), agg, on="timestamp", direction="backward")
    zf = _zone_features(result[["timestamp", "close"]], sd)
    zf = zf.drop(columns=["close"])
    result = result.merge(zf, on="timestamp", how="left", validate="one_to_one")

    # Family-level evidence flags. These are intentionally descriptive, not trade signals.
    result["structure_bullish"] = result.get("structure_direction", pd.Series(index=result.index, dtype=object)).eq("bullish")
    result["structure_bearish"] = result.get("structure_direction", pd.Series(index=result.index, dtype=object)).eq("bearish")
    result["smc_bullish_activity"] = result["smc_bullish_count_20"] > result["smc_bearish_count_20"]
    result["smc_bearish_activity"] = result["smc_bearish_count_20"] > result["smc_bullish_count_20"]
    result["price_action_bullish"] = result.get("bullish_rejection", False) | result.get("engulfing_bullish", False)
    result["price_action_bearish"] = result.get("bearish_rejection", False) | result.get("engulfing_bearish", False)
    result["location_near_zone"] = result["nearest_zone_distance"].notna()

    # Explicit placeholders: these families are not implemented in V15 and must not
    # be silently treated as neutral/zero evidence.
    result["fundamental_status"] = pd.NA
    result["trendline_status"] = pd.NA
    result["divergence_status"] = pd.NA
    result["trendline_touch_ok"] = result.get("trendline_touches", pd.Series(index=result.index, dtype=float)).fillna(0) >= 3
    result["divergence_recent"] = result.get("divergence_event_count", pd.Series(index=result.index, dtype=float)).fillna(0) > 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a unified, descriptive confluence/context dataset without trade decisions.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--structure-dir", type=Path, default=Path("data/processed/structure"))
    parser.add_argument("--smc-dir", type=Path, default=Path("data/processed/smc"))
    parser.add_argument("--price-action-dir", type=Path, default=Path("data/processed/price_action"))
    parser.add_argument("--supply-demand-dir", type=Path, default=Path("data/processed/supply_demand"))
    parser.add_argument("--flow-dir", type=Path, default=Path("data/processed/flow"))
    parser.add_argument("--trendline-dir", type=Path, default=Path("data/processed/trendlines"))
    parser.add_argument("--divergence-dir", type=Path, default=Path("data/processed/divergence"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/confluence"))
    args = parser.parse_args()
    for tf in ("D1", "H4", "H1", "M15", "M5"):
        paths = {
            "base": args.input_dir / f"XAUUSD_{tf}.parquet",
            "structure": args.structure_dir / f"XAUUSD_{tf}_structure.parquet",
            "smc": args.smc_dir / f"XAUUSD_{tf}_smc.parquet",
            "price_action": args.price_action_dir / f"XAUUSD_{tf}_price_action.parquet",
            "supply_demand": args.supply_demand_dir / f"XAUUSD_{tf}_supply_demand.parquet",
            "flow": args.flow_dir / f"XAUUSD_{tf}_flow_context.parquet",
            "trendlines": args.trendline_dir / f"XAUUSD_{tf}_trendlines.parquet",
            "divergence": args.divergence_dir / f"XAUUSD_{tf}_divergence.parquet",
        }
        if not paths["base"].exists():
            print(f"{tf}: SKIP (missing base input)")
            continue
        out = args.output_dir / f"XAUUSD_{tf}_confluence.parquet"
        build_confluence(paths["base"], paths["structure"], paths["smc"], paths["price_action"], paths["supply_demand"], paths["flow"], out, paths["trendlines"], paths["divergence"])
        print(f"{tf}: CONFLUENCE_ROWS={len(pd.read_parquet(out)):,} -> {out.resolve()}")


if __name__ == "__main__":
    main()
