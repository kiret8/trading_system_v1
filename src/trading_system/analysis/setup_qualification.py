from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from trading_system.analysis.confluence_score import _family_fundamental
from trading_system.fundamental.replay import snapshot_at

TARGET_TIMEFRAMES = ("M15", "M5")
QUALIFICATION_THRESHOLD = 75.0


def _bool(df: pd.DataFrame, col: str, default: bool = False) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=bool)
    return df[col].fillna(default).astype(bool)


def _num(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").fillna(default)


def _str(df: pd.DataFrame, col: str, default: str = "unknown") -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=object)
    return df[col].fillna(default).astype(str)


def _zone_type(df: pd.DataFrame) -> pd.Series:
    if "nearest_zone_type" in df.columns:
        return df["nearest_zone_type"].fillna("none").astype(str)
    return pd.Series("none", index=df.index)


def qualify_frame(df: pd.DataFrame, threshold: float = QUALIFICATION_THRESHOLD) -> pd.DataFrame:
    """Build a descriptive setup-qualification state without placing orders.

    The engine deliberately separates:
      - hard safety/data gates,
      - directional context,
      - location/retest evidence,
      - trigger evidence,
      - and reverse-specific divergence rules.
    """
    x = df.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    x = x.sort_values("timestamp").reset_index(drop=True)

    score = _num(x, "confluence_score", 0.0)
    complete = _bool(x, "is_complete", False)
    hard_block = _bool(x, "hard_block", False)
    macro_conflict = _bool(x, "macro_conflict", False)
    mtf_conflict = _bool(x, "mtf_conflict", False)
    news_lock = _bool(x, "news_lock", False)
    zone_near = _bool(x, "location_near_zone", False)
    zone = _zone_type(x)

    structure_dir = _str(x, "structure_direction", "unknown")
    mtf_state = _str(x, "mtf_context_state", "unknown")
    target_bias = _str(x, "direction_bias", "neutral")

    pa_bull = _bool(x, "price_action_bullish", False)
    pa_bear = _bool(x, "price_action_bearish", False)
    smc_dir = _str(x, "smc_latest_direction", "unknown")
    div_bull = _bool(x, "divergence_bullish", False)
    div_bear = _bool(x, "divergence_bearish", False)

    # A retest is a stronger location signal than proximity alone.
    retest_bull = _bool(x, "retest_demand", False)
    retest_bear = _bool(x, "retest_supply", False)
    zone_bull = zone.eq("demand") | retest_bull
    zone_bear = zone.eq("supply") | retest_bear

    trigger_bull = pa_bull | smc_dir.eq("bullish")
    trigger_bear = pa_bear | smc_dir.eq("bearish")

    # Continuation candidates follow the higher-timeframe state.
    continuation_long = (
        mtf_state.eq("bullish")
        & (target_bias.eq("bullish") | structure_dir.eq("bullish"))
        & zone_bull
        & trigger_bull
    )
    continuation_short = (
        mtf_state.eq("bearish")
        & (target_bias.eq("bearish") | structure_dir.eq("bearish"))
        & zone_bear
        & trigger_bear
    )

    # Reverse candidates require divergence + opposite-side location + structure confirmation.
    reverse_long = (
        div_bull
        & zone_bull
        & (structure_dir.eq("bullish") | _bool(x, "structure_bullish", False))
    )
    reverse_short = (
        div_bear
        & zone_bear
        & (structure_dir.eq("bearish") | _bool(x, "structure_bearish", False))
    )

    # Divergence is never standalone. A reverse candidate must have location and structure.
    x["continuation_long"] = continuation_long
    x["continuation_short"] = continuation_short
    x["reverse_long_candidate"] = reverse_long
    x["reverse_short_candidate"] = reverse_short
    x["reverse_confirmation_present"] = reverse_long | reverse_short

    has_setup = continuation_long | continuation_short | reverse_long | reverse_short
    directional_conflict = continuation_long & continuation_short | reverse_long & reverse_short
    x["directional_conflict"] = directional_conflict

    x["setup_direction"] = np.select(
        [continuation_long | reverse_long, continuation_short | reverse_short],
        ["long", "short"],
        default="none",
    )
    x["setup_type"] = np.select(
        [reverse_long | reverse_short, continuation_long | continuation_short],
        ["reversal_candidate", "continuation_candidate"],
        default="none",
    )

    x["setup_location_confirmed"] = zone_bull | zone_bear
    x["setup_trigger_confirmed"] = trigger_bull | trigger_bear
    x["setup_has_divergence"] = div_bull | div_bear

    gate_reasons = []
    # macro_conflict is intentionally NOT a gate: fundamentals are soft context.
    blocked = hard_block | (~complete) | mtf_conflict | news_lock | directional_conflict
    for i in range(len(x)):
        reasons: list[str] = []
        if not bool(complete.iloc[i]): reasons.append("incomplete_bar")
        # Macro conflict is retained as diagnostic data, but never blocks setup reading.
        if bool(mtf_conflict.iloc[i]): reasons.append("mtf_conflict")
        if bool(news_lock.iloc[i]): reasons.append("news_lock")
        if bool(directional_conflict.iloc[i]): reasons.append("directional_conflict")
        if bool(hard_block.iloc[i]) and not reasons: reasons.append("upstream_hard_block")
        gate_reasons.append("|".join(reasons))
    x["setup_blocked"] = blocked
    x["setup_block_reason"] = gate_reasons

    x["setup_score"] = score
    x["setup_threshold"] = threshold
    qualifies = has_setup & (score >= threshold) & ~blocked
    x["setup_qualification"] = np.where(
        blocked,
        "BLOCKED",
        np.where(qualifies, "QUALIFIED_REVIEW", "NOT_QUALIFIED"),
    )

    # Readable diagnostic state for research outputs.
    x["setup_location_quality"] = np.select(
        [zone_near & (zone_bull | zone_bear), (zone_bull | zone_bear)],
        ["near_zone", "zone_aligned"],
        default="none",
    )
    x["setup_trigger_quality"] = np.select(
        [trigger_bull & trigger_bear, trigger_bull, trigger_bear],
        ["conflicted", "bullish", "bearish"],
        default="none",
    )
    x["setup_direction_confidence"] = np.select(
        [x["setup_direction"].eq("long") & continuation_long, x["setup_direction"].eq("short") & continuation_short,
         x["setup_direction"].eq("long") & reverse_long, x["setup_direction"].eq("short") & reverse_short],
        ["continuation", "continuation", "reversal", "reversal"],
        default="none",
    )
    return x


def _load(path: Path) -> pd.DataFrame:
    x = pd.read_parquet(path)
    if "timestamp" not in x.columns:
        raise ValueError(f"Missing timestamp in {path}")
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    return x.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)


def _enrich_fundamental_context(scoring: pd.DataFrame, processed_dir: Path) -> pd.DataFrame:
    """Attach causal historical fundamental context only to plausible setup rows.

    Fundamental context is soft: it changes the confluence score and diagnostics,
    while only scheduled high-impact news_lock can block setup reading.
    """
    events_path = processed_dir / "fundamental" / "news_events.parquet"
    daily_path = processed_dir / "fundamental" / "gdelt_daily_context.parquet"
    if not events_path.exists() and not daily_path.exists():
        return scoring

    events = pd.read_parquet(events_path) if events_path.exists() else pd.DataFrame()
    daily = pd.read_parquet(daily_path) if daily_path.exists() else pd.DataFrame()
    if events.empty and daily.empty:
        return scoring

    x = scoring.copy()
    # Only evaluate fundamentals where the existing SMC/price-action evidence
    # can actually produce a setup candidate. This keeps the replay causal and
    # avoids calculating snapshots for every historical bar.
    mtf = _str(x, "mtf_context_state", "unknown")
    direction = _str(x, "direction_bias", "neutral")
    structure = _str(x, "structure_direction", "unknown")
    zone = _zone_type(x)
    zone_near = _bool(x, "location_near_zone", False)
    zone_bull = zone.eq("demand") | _bool(x, "retest_demand", False)
    zone_bear = zone.eq("supply") | _bool(x, "retest_supply", False)
    trigger_bull = _bool(x, "price_action_bullish", False) | _str(x, "smc_latest_direction", "unknown").eq("bullish")
    trigger_bear = _bool(x, "price_action_bearish", False) | _str(x, "smc_latest_direction", "unknown").eq("bearish")
    cont_long = mtf.eq("bullish") & (direction.eq("bullish") | structure.eq("bullish")) & zone_bull & trigger_bull
    cont_short = mtf.eq("bearish") & (direction.eq("bearish") | structure.eq("bearish")) & zone_bear & trigger_bear
    rev_long = _bool(x, "divergence_bullish", False) & zone_bull & (structure.eq("bullish") | _bool(x, "structure_bullish", False))
    rev_short = _bool(x, "divergence_bearish", False) & zone_bear & (structure.eq("bearish") | _bool(x, "structure_bearish", False))
    candidate = cont_long | cont_short | rev_long | rev_short

    snapshots = {}
    for ts in x.loc[candidate, "timestamp"]:
        snap = snapshot_at(events, ts, daily_context=daily)
        snapshots[pd.Timestamp(ts)] = snap

    if not snapshots:
        return x

    for col in ("gold_bias", "usd_bias", "geopolitical_risk", "inflation_pressure",
                "monetary_policy_bias", "energy_pressure", "macro_confidence",
                "macro_conflict", "active_high_impact_events", "news_lock",
                "news_lock_reason", "fundamental_available"):
        if col not in x.columns:
            x[col] = pd.NA

    for idx in x.index[candidate]:
        snap = snapshots[pd.Timestamp(x.at[idx, "timestamp"])]
        x.at[idx, "gold_bias"] = snap.gold_bias
        x.at[idx, "usd_bias"] = snap.usd_bias
        x.at[idx, "geopolitical_risk"] = snap.geopolitical_risk
        x.at[idx, "inflation_pressure"] = snap.inflation_pressure
        x.at[idx, "monetary_policy_bias"] = snap.monetary_policy_bias
        x.at[idx, "energy_pressure"] = snap.energy_pressure
        x.at[idx, "macro_confidence"] = snap.macro_confidence
        x.at[idx, "macro_conflict"] = snap.macro_conflict
        x.at[idx, "active_high_impact_events"] = snap.active_high_impact_events
        x.at[idx, "news_lock"] = snap.news_lock_active
        x.at[idx, "news_lock_reason"] = snap.news_lock_reason
        x.at[idx, "fundamental_available"] = snap.available

    candidate_frame = x.loc[candidate].copy()
    fundamental_score, _ = _family_fundamental(candidate_frame)
    x.loc[candidate, "score_fundamental"] = fundamental_score.to_numpy()
    # Existing confluence score already contains a neutral fundamental family
    # at 50. Replace that neutral contribution with the historical snapshot.
    x.loc[candidate, "confluence_score"] = (
        x.loc[candidate, "confluence_score"]
        + 0.2 * (fundamental_score.to_numpy() - 50.0)
    ).clip(0, 100)
    return x


def build_setup_inputs(processed_dir: Path, tf: str) -> pd.DataFrame:
    scoring = _load(processed_dir / "scoring" / f"XAUUSD_{tf}_scoring.parquet")
    mtf_path = processed_dir / "mtf_context" / f"XAUUSD_{tf}_mtf_context.parquet"
    if mtf_path.exists():
        mtf = _load(mtf_path)
        cols = [c for c in mtf.columns if c not in scoring.columns and c != "timestamp"]
        if cols:
            scoring = pd.merge_asof(scoring.sort_values("timestamp"), mtf[["timestamp", *cols]].sort_values("timestamp"), on="timestamp", direction="backward")
    # Optional event layers, if already generated by the user.
    for subdir, suffix in (("zone_retests", "retest"), ("news", "news")):
        p = processed_dir / subdir / f"XAUUSD_{tf}_{suffix}.parquet"
        if p.exists():
            extra = _load(p)
            cols = [c for c in extra.columns if c != "timestamp" and c not in scoring.columns]
            if cols:
                scoring = pd.merge_asof(scoring.sort_values("timestamp"), extra[["timestamp", *cols]].sort_values("timestamp"), on="timestamp", direction="backward")
    return _enrich_fundamental_context(scoring, processed_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build descriptive setup qualification states for M15/M5.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/setup"))
    parser.add_argument("--threshold", type=float, default=QUALIFICATION_THRESHOLD)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for tf in TARGET_TIMEFRAMES:
        path = args.input_dir / "scoring" / f"XAUUSD_{tf}_scoring.parquet"
        if not path.exists():
            print(f"{tf}: SKIP (missing scoring dataset)")
            continue
        inp = build_setup_inputs(args.input_dir, tf)
        out = qualify_frame(inp, args.threshold)
        dest = args.output_dir / f"XAUUSD_{tf}_setup.parquet"
        out.to_parquet(dest, index=False)
        counts = out["setup_qualification"].value_counts().to_dict()
        print(f"{tf}: SETUP_ROWS={len(out):,} QUALIFICATION={counts} -> {dest.resolve()}")


if __name__ == "__main__":
    main()
