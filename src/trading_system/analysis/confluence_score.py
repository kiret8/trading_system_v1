from __future__ import annotations

import argparse
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd

FAMILY_WEIGHTS = {
    "context": 15.0,
    "location": 20.0,
    "structure": 20.0,
    "trigger": 20.0,
    "flow": 15.0,
    "fundamental": 10.0,
}

THRESHOLD = 75.0
STRONG_THRESHOLD = 85.0
A_PLUS_THRESHOLD = 90.0

@dataclass(frozen=True)
class ScoreResult:
    score: float
    state: str
    blocked: bool
    reason: str


def _num(s: pd.Series, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").fillna(default)


def _bool(s: pd.Series | None, index: pd.Index, default: bool = False) -> pd.Series:
    if s is None:
        return pd.Series(default, index=index, dtype=bool)
    return s.fillna(default).astype(bool)


def _family_context(df: pd.DataFrame) -> pd.Series:
    bull = _bool(df.get("structure_bullish"), df.index)
    bear = _bool(df.get("structure_bearish"), df.index)
    smc_bull = _bool(df.get("smc_bullish_activity"), df.index)
    smc_bear = _bool(df.get("smc_bearish_activity"), df.index)
    bias = pd.Series(50.0, index=df.index)
    bias += bull.astype(float) * 25 + smc_bull.astype(float) * 15
    bias -= bear.astype(float) * 25 + smc_bear.astype(float) * 15
    return bias.clip(0, 100)


def _family_location(df: pd.DataFrame) -> pd.Series:
    score = pd.Series(50.0, index=df.index)
    near_zone = _bool(df.get("location_near_zone"), df.index)
    demand = df.get("nearest_zone_type", pd.Series(index=df.index, dtype=object)).eq("demand")
    supply = df.get("nearest_zone_type", pd.Series(index=df.index, dtype=object)).eq("supply")
    score += near_zone.astype(float) * 20
    score += demand.astype(float) * 15
    score -= supply.astype(float) * 15

    inside_value = _bool(df.get("inside_prev_value_area"), df.index)
    above_value = _bool(df.get("above_prev_value_area"), df.index)
    below_value = _bool(df.get("below_prev_value_area"), df.index)
    # Value-area location is contextual, so it carries smaller weight than a validated zone.
    score += inside_value.astype(float) * 5
    score += (above_value.astype(float) - below_value.astype(float)) * 2
    return score.clip(0, 100)


def _family_structure(df: pd.DataFrame) -> pd.Series:
    out = pd.Series(50.0, index=df.index)
    direction = df.get("structure_direction", pd.Series(index=df.index, dtype=object))
    strength = df.get("structure_strength", pd.Series(index=df.index, dtype=object)).astype(str).str.lower()
    out += direction.eq("bullish").astype(float) * 25
    out -= direction.eq("bearish").astype(float) * 25
    out += strength.eq("strong").astype(float) * 10
    return out.clip(0, 100)


def _family_trigger(df: pd.DataFrame) -> pd.Series:
    out = pd.Series(50.0, index=df.index)
    out += _bool(df.get("price_action_bullish"), df.index).astype(float) * 18
    out -= _bool(df.get("price_action_bearish"), df.index).astype(float) * 18
    smc_dir = df.get("smc_latest_direction", pd.Series(index=df.index, dtype=object))
    out += smc_dir.eq("bullish").astype(float) * 14
    out -= smc_dir.eq("bearish").astype(float) * 14
    div_b = _bool(df.get("divergence_bullish"), df.index)
    div_s = _bool(df.get("divergence_bearish"), df.index)
    out += div_b.astype(float) * 10
    out -= div_s.astype(float) * 10
    return out.clip(0, 100)


def _family_flow(df: pd.DataFrame) -> pd.Series:
    out = pd.Series(50.0, index=df.index)
    rv = _num(df.get("relative_volume_20", pd.Series(index=df.index)), 1.0)
    z = _num(df.get("volume_zscore_50", pd.Series(index=df.index)), 0.0)
    out += ((rv.clip(0.5, 2.5) - 1.0) * 15).clip(-15, 15)
    out += (z.clip(-2.0, 2.0) * 7.5).clip(-15, 15)
    return out.clip(0, 100)


def _family_fundamental(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    # Fundamental data is optional until live providers are configured.
    out = pd.Series(50.0, index=df.index)
    available = pd.Series(False, index=df.index)
    if "macro_confidence" in df.columns:
        conf = _num(df["macro_confidence"])
        gold_bias = df.get("gold_bias", pd.Series(index=df.index, dtype=object))
        direction = df.get("direction_bias", pd.Series("neutral", index=df.index, dtype=object))
        conflict = _bool(df.get("macro_conflict"), df.index)
        # Fundamentals are directional context: supportive macro evidence raises
        # the family score, opposing evidence lowers it. Conflict remains neutral.
        long_support = direction.eq("bullish") & gold_bias.eq("bullish")
        short_support = direction.eq("bearish") & gold_bias.eq("bearish")
        long_conflict = direction.eq("bullish") & gold_bias.eq("bearish")
        short_conflict = direction.eq("bearish") & gold_bias.eq("bullish")
        out += (long_support | short_support).astype(float) * 20
        out -= (long_conflict | short_conflict).astype(float) * 20
        out += (conf - 0.5).clip(-0.5, 0.5) * 20
        out.loc[conflict] = 50.0  # conflicting fundamentals remain neutral, not blocked
        available = True
    return out.clip(0, 100), available


def score_frame(df: pd.DataFrame, threshold: float = THRESHOLD) -> pd.DataFrame:
    x = df.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    x = x.sort_values("timestamp").reset_index(drop=True)
    families = {
        "context": _family_context(x),
        "location": _family_location(x),
        "structure": _family_structure(x),
        "trigger": _family_trigger(x),
        "flow": _family_flow(x),
    }
    fundamental, fundamental_available = _family_fundamental(x)
    families["fundamental"] = fundamental

    for name, values in families.items():
        x[f"score_{name}"] = values

    # Family-level weighting prevents the same underlying signal from being counted multiple
    # times as independent components. This is a research baseline, not a tuned strategy.
    x["confluence_score_raw"] = sum(x[f"score_{n}"] * w / 100.0 for n, w in FAMILY_WEIGHTS.items())
    # Calibrated research scale: family scores are centered on 50, so stretch the
    # aggregate around a neutral midpoint instead of creating an artificial ~73 max.
    # This is a baseline transform, not optimized on historical PnL.
    x["fundamental_available"] = fundamental_available

    complete = _bool(x.get("is_complete"), x.index, default=False)
    # Macro conflict is a soft fundamental condition. It must never hard-block
    # an otherwise valid SMC setup. Scheduled high-impact news is handled
    # separately through news_lock.
    x["hard_block"] = ~complete
    x["hard_block_reason"] = np.where(~complete, "incomplete_bar", "")

    x["confluence_score"] = (50.0 + 2.0 * (x["confluence_score_raw"] - 50.0)).clip(0, 100)
    valid_score = x["confluence_score"] >= threshold
    x["qualification"] = np.where(x["hard_block"], "BLOCKED", np.where(valid_score, "QUALIFIED_REVIEW", "REJECTED"))

    x["score_band"] = np.select(
        [x["confluence_score"] >= A_PLUS_THRESHOLD, x["confluence_score"] >= STRONG_THRESHOLD, x["confluence_score"] >= threshold],
        ["A+", "STRONG", "VALID"],
        default="BELOW_THRESHOLD",
    )

    # Direction is descriptive only; it does not submit or execute an order.
    bull_cols = ["structure_bullish", "price_action_bullish", "smc_bullish_activity", "divergence_bullish"]
    bear_cols = ["structure_bearish", "price_action_bearish", "smc_bearish_activity", "divergence_bearish"]
    bull = sum(_bool(x.get(c), x.index).astype(int) for c in bull_cols)
    bear = sum(_bool(x.get(c), x.index).astype(int) for c in bear_cols)
    x["direction_bias"] = np.select([bull > bear, bear > bull], ["bullish", "bearish"], default="neutral")
    return x


def main() -> None:
    parser = argparse.ArgumentParser(description="Score descriptive confluence evidence by family.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/confluence"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/scoring"))
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for tf in ("D1", "H4", "H1", "M15", "M5"):
        inp = args.input_dir / f"XAUUSD_{tf}_confluence.parquet"
        if not inp.exists():
            print(f"{tf}: SKIP (missing {inp})")
            continue
        df = pd.read_parquet(inp)
        out = score_frame(df, threshold=args.threshold)
        path = args.output_dir / f"XAUUSD_{tf}_scoring.parquet"
        out.to_parquet(path, index=False)
        print(f"{tf}: SCORING_ROWS={len(out):,} -> {path.resolve()}")

if __name__ == "__main__":
    main()
