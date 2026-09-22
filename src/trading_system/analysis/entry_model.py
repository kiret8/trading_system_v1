from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_TIMEFRAMES = ("M15", "M5")


def _bool(df: pd.DataFrame, col: str, default: bool = False) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=bool)
    return df[col].fillna(default).astype(bool)


def _str(df: pd.DataFrame, col: str, default: str = "unknown") -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=object)
    return df[col].fillna(default).astype(str)


def _num(df: pd.DataFrame, col: str, default: float = np.nan) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def build_entry_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Build a deterministic, research-only trigger/entry-readiness state.

    This layer does not place orders or size positions. It converts a qualified setup
    into a trigger state only when the required confirmation is present.
    """
    x = df.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    x = x.sort_values("timestamp").reset_index(drop=True)

    qualification = _str(x, "setup_qualification", "NOT_QUALIFIED")
    setup_type = _str(x, "setup_type", "none")
    direction = _str(x, "setup_direction", "none")
    zone_type = _str(x, "nearest_zone_type", "none")

    retest_demand = _bool(x, "retest_demand")
    retest_supply = _bool(x, "retest_supply")
    retest_present = retest_demand | retest_supply | _bool(x, "zone_retest_present")

    pa_bull = _bool(x, "price_action_bullish")
    pa_bear = _bool(x, "price_action_bearish")
    engulf_bull = _bool(x, "engulfing_bullish")
    engulf_bear = _bool(x, "engulfing_bearish")
    rejection_bull = _bool(x, "bullish_rejection")
    rejection_bear = _bool(x, "bearish_rejection")

    structure_bull = _bool(x, "structure_bullish")
    structure_bear = _bool(x, "structure_bearish")
    divergence_bull = _bool(x, "divergence_bullish")
    divergence_bear = _bool(x, "divergence_bearish")

    flow_status = _str(x, "flow_status", "UNAVAILABLE")
    flow_verified = _bool(x, "flow_verified")
    delta = _num(x, "delta", 0.0).fillna(0.0)
    proxy_delta = _num(x, "proxy_delta", 0.0).fillna(0.0)
    flow_bull = (flow_verified & (delta > 0)) | (~flow_verified & flow_status.eq("PROXY") & (proxy_delta > 0))
    flow_bear = (flow_verified & (delta < 0)) | (~flow_verified & flow_status.eq("PROXY") & (proxy_delta < 0))

    # A verified CVD confirmation has precedence. A proxy can confirm but is not equivalent.
    x["entry_flow_confirmation"] = np.select(
        [flow_verified & (delta > 0), flow_verified & (delta < 0), flow_status.eq("PROXY") & (proxy_delta > 0), flow_status.eq("PROXY") & (proxy_delta < 0)],
        ["verified_bullish", "verified_bearish", "proxy_bullish", "proxy_bearish"],
        default="unavailable",
    )

    trigger_bull = pa_bull | engulf_bull | rejection_bull
    trigger_bear = pa_bear | engulf_bear | rejection_bear

    continuation_long = qualification.eq("QUALIFIED_REVIEW") & setup_type.eq("continuation_candidate") & direction.eq("long") & retest_present & trigger_bull & structure_bull
    continuation_short = qualification.eq("QUALIFIED_REVIEW") & setup_type.eq("continuation_candidate") & direction.eq("short") & retest_present & trigger_bear & structure_bear

    reversal_long = (
        qualification.eq("QUALIFIED_REVIEW")
        & setup_type.eq("reversal_candidate")
        & direction.eq("long")
        & retest_present
        & divergence_bull
        & trigger_bull
        & structure_bull
    )
    reversal_short = (
        qualification.eq("QUALIFIED_REVIEW")
        & setup_type.eq("reversal_candidate")
        & direction.eq("short")
        & retest_present
        & divergence_bear
        & trigger_bear
        & structure_bear
    )

    # Flow confirmation is a quality enhancer rather than a hard requirement when only a proxy is available.
    x["entry_trigger_confirmed"] = trigger_bull | trigger_bear
    x["entry_retest_confirmed"] = retest_present
    x["entry_structure_confirmed"] = (direction.eq("long") & structure_bull) | (direction.eq("short") & structure_bear)
    x["entry_divergence_confirmed"] = (direction.eq("long") & divergence_bull) | (direction.eq("short") & divergence_bear)
    x["entry_flow_bullish"] = flow_bull
    x["entry_flow_bearish"] = flow_bear

    x["continuation_long_trigger"] = continuation_long
    x["continuation_short_trigger"] = continuation_short
    x["reversal_long_trigger"] = reversal_long
    x["reversal_short_trigger"] = reversal_short

    long_ready = continuation_long | reversal_long
    short_ready = continuation_short | reversal_short
    directional_conflict = long_ready & short_ready
    x["entry_directional_conflict"] = directional_conflict

    # Do not turn weak/unknown flow into a fake confirmation.
    x["entry_flow_aligned"] = np.select(
        [direction.eq("long") & flow_bull, direction.eq("short") & flow_bear, direction.eq("long") & flow_bear, direction.eq("short") & flow_bull],
        ["aligned", "aligned", "opposed", "opposed"],
        default="neutral_or_unavailable",
    )

    x["entry_readiness"] = np.select(
        [directional_conflict, long_ready, short_ready],
        ["BLOCKED_CONFLICT", "READY_FOR_RISK_REVIEW_LONG", "READY_FOR_RISK_REVIEW_SHORT"],
        default="NOT_READY",
    )

    # A simple research reference level; no order is submitted and no stop/size is inferred here.
    close = _num(x, "close")
    x["entry_reference_price"] = close
    x["entry_model_note"] = np.select(
        [long_ready, short_ready],
        ["triggered_long_setup; pass to risk/validation", "triggered_short_setup; pass to risk/validation"],
        default="no_trigger",
    )
    return x


def _load(path: Path) -> pd.DataFrame:
    x = pd.read_parquet(path)
    if "timestamp" not in x.columns:
        raise ValueError(f"Missing timestamp in {path}")
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    return x.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)


def build_inputs(input_dir: Path, tf: str) -> pd.DataFrame:
    setup = _load(input_dir / "setup" / f"XAUUSD_{tf}_setup.parquet")
    # Bring in any available flow/retest information that is not already present.
    for subdir, suffix in (("flow", "flow_context"), ("zone_retests", "retest"), ("cvd", "cvd")):
        p = input_dir / subdir / f"XAUUSD_{tf}_{suffix}.parquet"
        if p.exists():
            extra = _load(p)
            cols = [c for c in extra.columns if c != "timestamp" and c not in setup.columns]
            if cols:
                setup = pd.merge_asof(
                    setup.sort_values("timestamp"),
                    extra[["timestamp", *cols]].sort_values("timestamp"),
                    on="timestamp",
                    direction="backward",
                )
    return setup


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic, research-only setup trigger/readiness states.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/entry"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for tf in TARGET_TIMEFRAMES:
        path = args.input_dir / "setup" / f"XAUUSD_{tf}_setup.parquet"
        if not path.exists():
            print(f"{tf}: SKIP (missing setup dataset)")
            continue
        out = build_entry_frame(build_inputs(args.input_dir, tf))
        dest = args.output_dir / f"XAUUSD_{tf}_entry.parquet"
        out.to_parquet(dest, index=False)
        print(f"{tf}: ENTRY_ROWS={len(out):,} -> {dest.resolve()}")


if __name__ == "__main__":
    main()
