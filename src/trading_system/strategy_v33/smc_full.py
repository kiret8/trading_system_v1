from __future__ import annotations
import pandas as pd
from .utils import prep, as_bool
from .feature_fusion import event_flags


def _event_frame(value: pd.DataFrame | None) -> pd.DataFrame:
    if value is None or value.empty:
        return pd.DataFrame(columns=["timestamp","event","direction"])
    x = value.copy()
    if "timestamp" not in x.columns:
        return pd.DataFrame(columns=["timestamp","event","direction"])
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    return x.sort_values("timestamp").reset_index(drop=True)


def enrich_smc_context(df: pd.DataFrame) -> pd.DataFrame:
    x = prep(df)
    out = x.copy()
    for target, candidates in {
        "structure_direction": ["structure_direction","direction"],
        "structure_event": ["structure_event","event"],
    }.items():
        if target not in out.columns:
            for c in candidates:
                if c in out.columns:
                    out[target] = out[c]
                    break
            else:
                out[target] = pd.NA
    for name in ("fvg_bullish","fvg_bearish","ob_bullish","ob_bearish","liquidity_sweep_bullish","liquidity_sweep_bearish","displacement_bullish","displacement_bearish"):
        if name not in out.columns:
            out[name] = False
        else:
            out[name] = out[name].map(lambda v: as_bool(v, False)).astype(bool)
    out["smc_bullish_context"] = out["structure_direction"].astype("string").eq("bullish") | out["fvg_bullish"] | out["ob_bullish"] | out["displacement_bullish"]
    out["smc_bearish_context"] = out["structure_direction"].astype("string").eq("bearish") | out["fvg_bearish"] | out["ob_bearish"] | out["displacement_bearish"]
    return out


def build_smc_setup_events(h4: pd.DataFrame, h1: pd.DataFrame, *, h4_events=None, h1_events=None, h4_structure=None, h1_structure=None) -> pd.DataFrame:
    """Build causal SMC origins from existing sparse SMC/structure parquet events or dense feature frames."""
    rows: list[dict] = []
    for raw, events, structures, tf, weight in ((h4,h4_events,h4_structure,"H4",2),(h1,h1_events,h1_structure,"H1",1)):
        ev = _event_frame(events)
        st = _event_frame(structures)
        if not ev.empty:
            merged = ev.copy()
            if not st.empty:
                merged = pd.concat([merged, st.assign(event=st["event"].map(lambda x: str(x)))], ignore_index=True, sort=False)
            for ts, g in merged.groupby("timestamp", sort=True):
                dirs = set(g.get("direction", pd.Series(dtype=str)).dropna().astype(str).str.lower())
                evs = set(g.get("event", pd.Series(dtype=str)).dropna().astype(str).str.upper())
                bull = "bullish" in dirs and bool(evs & {"FVG","DISPLACEMENT","ORDER_BLOCK_CANDIDATE","LIQUIDITY_SWEEP","BOS","CHOCH"})
                bear = "bearish" in dirs and bool(evs & {"FVG","DISPLACEMENT","ORDER_BLOCK_CANDIDATE","LIQUIDITY_SWEEP","BOS","CHOCH"})
                if bull == bear:
                    continue
                direction = "bullish" if bull else "bearish"
                rows.append({"timestamp":ts,"timeframe":tf,"direction":direction,"event":"|".join(sorted(evs)),"weight":weight,"reference":f"{tf}:{ts.isoformat()}"})
            continue
        dense = enrich_smc_context(raw)
        for _, r in dense.iterrows():
            bull = as_bool(r.get("smc_bullish_context", False)); bear = as_bool(r.get("smc_bearish_context", False))
            if bull == bear: continue
            rows.append({"timestamp":r.timestamp,"timeframe":tf,"direction":"bullish" if bull else "bearish","event":str(r.get("structure_event","context")),"weight":weight,"reference":f"{tf}:{r.timestamp.isoformat()}"})
    if not rows:
        return pd.DataFrame(columns=["timestamp","timeframe","direction","event","weight","reference"])
    return pd.DataFrame(rows).drop_duplicates(["timestamp","timeframe","direction"]).sort_values("timestamp").reset_index(drop=True)
