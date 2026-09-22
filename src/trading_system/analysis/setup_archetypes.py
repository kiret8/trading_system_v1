from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_TIMEFRAMES = ("M15", "M5")

ARCHETYPES = (
    "sd_retest_continuation",
    "smc_continuation",
    "sweep_divergence_reversal",
)


def _bool(df: pd.DataFrame, col: str, default=False) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=bool)
    return df[col].fillna(default).astype(bool)


def _str(df: pd.DataFrame, col: str, default="unknown") -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=object)
    return df[col].fillna(default).astype(str).str.lower()


def _load(path: Path) -> pd.DataFrame:
    x = pd.read_parquet(path)
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    return x.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)


def _asof_attach(base: pd.DataFrame, extra: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    if extra.empty:
        return base
    cols = [c for c in extra.columns if c != "timestamp" and c not in base.columns]
    if prefix:
        renamed = extra[["timestamp", *cols]].rename(columns={c: prefix + c for c in cols})
    else:
        renamed = extra[["timestamp", *cols]]
    return pd.merge_asof(base.sort_values("timestamp"), renamed.sort_values("timestamp"), on="timestamp", direction="backward")


def _attach_latest_divergence(base: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return base
    e = events.copy().sort_values("timestamp")
    e["timestamp"] = pd.to_datetime(e["timestamp"], utc=True, errors="raise")
    e["div_event_kind"] = e["kind"].astype(str)
    e["div_event_strength"] = pd.to_numeric(e["strength"], errors="coerce").fillna(0.0)
    e["div_event_confirmed"] = e.get("confirmed", True)
    keep = e[["timestamp", "div_event_kind", "div_event_strength", "div_event_confirmed"]].drop_duplicates("timestamp", keep="last")
    return pd.merge_asof(base.sort_values("timestamp"), keep, on="timestamp", direction="backward")


def build_archetypes(df: pd.DataFrame, threshold: float = 75.0) -> pd.DataFrame:
    x = df.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    x = x.sort_values("timestamp").reset_index(drop=True)

    complete = _bool(x, "is_complete", False)
    score = pd.to_numeric(x.get("confluence_score"), errors="coerce").fillna(0.0) if "confluence_score" in x.columns else pd.Series(0.0, index=x.index)
    mtf = _str(x, "mtf_context_state")
    structure = _str(x, "structure_direction")
    smc = _str(x, "smc_latest_direction")
    zone = _str(x, "nearest_zone_type", "none")
    location = _bool(x, "location_near_zone", False)
    pa_b = _bool(x, "price_action_bullish", False)
    pa_s = _bool(x, "price_action_bearish", False)
    retest_d = _bool(x, "retest_demand", False)
    retest_s = _bool(x, "retest_supply", False)
    div_kind = _str(x, "div_event_kind", "none")
    div_conf = _bool(x, "div_event_confirmed", False)
    div_strength = pd.to_numeric(x.get("div_event_strength"), errors="coerce").fillna(0.0) if "div_event_strength" in x.columns else pd.Series(0.0,index=x.index)

    long_sd = mtf.eq("bullish") & structure.eq("bullish") & (zone.eq("demand") | retest_d) & (retest_d | location) & pa_b
    short_sd = mtf.eq("bearish") & structure.eq("bearish") & (zone.eq("supply") | retest_s) & (retest_s | location) & pa_s
    long_smc = mtf.eq("bullish") & structure.eq("bullish") & smc.eq("bullish") & pa_b
    short_smc = mtf.eq("bearish") & structure.eq("bearish") & smc.eq("bearish") & pa_s

    rev_long = div_kind.isin(["regular_bullish", "hidden_bullish"]) & div_conf & (div_strength >= 70) & (zone.eq("demand") | retest_d) & (structure.eq("bullish") | _bool(x,"structure_bullish",False)) & pa_b
    rev_short = div_kind.isin(["regular_bearish", "hidden_bearish"]) & div_conf & (div_strength >= 70) & (zone.eq("supply") | retest_s) & (structure.eq("bearish") | _bool(x,"structure_bearish",False)) & pa_s

    x["archetype_sd_retest_continuation"] = long_sd | short_sd
    x["archetype_smc_continuation"] = long_smc | short_smc
    x["archetype_sweep_divergence_reversal"] = rev_long | rev_short

    # A lower-timeframe counter-move versus the HTF is a pullback, not a true conflict.
    # True conflict is represented by an explicitly mixed/conflicted HTF state.
    htf = _str(x, "htf_alignment", "none")
    htf_conflict = _bool(x, "htf_conflict", False) | htf.isin(["conflict", "mixed", "neutral_conflict"]) | mtf.isin(["conflict", "mixed"])
    x["true_mtf_conflict"] = htf_conflict
    x["pullback_state"] = np.select([htf.eq("bullish") & mtf.eq("bearish"), htf.eq("bearish") & mtf.eq("bullish")], ["bearish_pullback", "bullish_pullback"], default="none")

    candidate = x[["archetype_sd_retest_continuation","archetype_smc_continuation","archetype_sweep_divergence_reversal"]].any(axis=1)
    x["setup_archetype"] = np.select([x["archetype_sweep_divergence_reversal"], x["archetype_sd_retest_continuation"], x["archetype_smc_continuation"]], ["sweep_divergence_reversal", "sd_retest_continuation", "smc_continuation"], default="none")
    x["setup_direction"] = np.select([rev_long | long_sd | long_smc, rev_short | short_sd | short_smc], ["long","short"], default="none")
    x["archetype_candidate"] = candidate
    x["archetype_score_eligible"] = candidate & complete & ~x["true_mtf_conflict"]
    x["archetype_qualification"] = np.select([~complete, x["true_mtf_conflict"], x["archetype_score_eligible"] & (score >= threshold)], ["BLOCKED_INCOMPLETE", "BLOCKED_TRUE_MTF_CONFLICT", "QUALIFIED_REVIEW",], default="NOT_QUALIFIED")
    x["archetype_score_threshold"] = threshold
    return x


def main() -> None:
    p = argparse.ArgumentParser(description="Classify M15/M5 setup archetypes without executing trades.")
    p.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--output-dir", type=Path, default=Path("data/processed/archetypes"))
    p.add_argument("--threshold", type=float, default=75.0)
    a = p.parse_args(); a.output_dir.mkdir(parents=True, exist_ok=True)
    for tf in TARGET_TIMEFRAMES:
        inp = _load(a.input_dir / "scoring" / f"XAUUSD_{tf}_scoring.parquet")
        mtf_p = a.input_dir / "mtf_context" / f"XAUUSD_{tf}_mtf_context.parquet"
        if mtf_p.exists(): inp = _asof_attach(inp, _load(mtf_p))
        div_p = a.input_dir / "divergence" / f"XAUUSD_{tf}_divergence.parquet"
        if div_p.exists(): inp = _attach_latest_divergence(inp, pd.read_parquet(div_p))
        z_p = a.input_dir / "zone_retests" / f"XAUUSD_{tf}_retest.parquet"
        if z_p.exists():
            zr = _load(z_p)
            # Reduce many zone events to timestamp-level flags, preserving whether demand/supply was retested.
            agg = zr.groupby("timestamp").agg(retest_demand=("zone_type", lambda s: bool((s.astype(str).str.lower()=="demand").any())), retest_supply=("zone_type", lambda s: bool((s.astype(str).str.lower()=="supply").any()))) .reset_index()
            inp = _asof_attach(inp, agg)
        out = build_archetypes(inp, a.threshold)
        dest = a.output_dir / f"XAUUSD_{tf}_archetypes.parquet"; out.to_parquet(dest,index=False)
        print(f"{tf}: ARCHETYPE_ROWS={len(out):,} -> {dest.resolve()}")

if __name__ == "__main__": main()
