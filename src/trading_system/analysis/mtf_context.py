from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

TIMEFRAMES = ("D1", "H4", "H1", "M15", "M5")


def _load(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    if "timestamp" not in df.columns:
        raise ValueError(f"Missing timestamp in {path}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="raise")
    return df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)


def _latest(base: pd.DataFrame, higher: pd.DataFrame, tf: str) -> pd.DataFrame:
    if higher.empty:
        return base
    cols = [
        c for c in (
            "timestamp", "structure_direction", "structure_strength", "structure_event",
            "confluence_score", "score_context", "score_location", "score_structure",
            "score_trigger", "score_flow", "score_fundamental", "direction_bias",
            "qualification", "hard_block", "fundamental_available",
        ) if c in higher.columns
    ]
    if not cols or len(cols) == 1:
        return base
    r = higher[cols].copy().rename(columns={c: f"{tf}_{c}" for c in cols if c != "timestamp"})
    return pd.merge_asof(
        base.sort_values("timestamp"),
        r.sort_values("timestamp"),
        on="timestamp",
        direction="backward",
        allow_exact_matches=True,
    )


def _state(values: pd.Series) -> pd.Series:
    return values.fillna("unknown").astype(str)


def build_mtf_context_frame(
    scoring_frames: dict[str, pd.DataFrame],
    target_tf: str,
) -> pd.DataFrame:
    if target_tf not in scoring_frames:
        raise ValueError(f"Unknown target timeframe: {target_tf}")
    base = scoring_frames[target_tf].copy()
    base["timestamp"] = pd.to_datetime(base["timestamp"], utc=True, errors="raise")
    base = base.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    result = base.copy()

    # Higher-timeframe context is carried forward only after the higher-TF bar timestamp.
    hierarchy = {"M5": ("M15", "H1", "H4", "D1"), "M15": ("H1", "H4", "D1"), "H1": ("H4", "D1"), "H4": ("D1",), "D1": ()}
    for tf in hierarchy[target_tf]:
        frame = scoring_frames.get(tf)
        if frame is not None and not frame.empty:
            result = _latest(result, frame, tf)

    # Explicit multi-timeframe relationship flags. Unknown is preserved rather than treated as bearish.
    def eq(tf: str, col: str, value: str) -> pd.Series:
        name = f"{tf}_{col}"
        return _state(result.get(name, pd.Series("unknown", index=result.index))).eq(value)

    target_dir = _state(result.get("direction_bias", pd.Series("unknown", index=result.index)))
    h1_dir = _state(result.get("H1_direction_bias", pd.Series("unknown", index=result.index)))
    h4_dir = _state(result.get("H4_direction_bias", pd.Series("unknown", index=result.index)))
    d1_dir = _state(result.get("D1_direction_bias", pd.Series("unknown", index=result.index)))
    m15_dir = _state(result.get("M15_direction_bias", pd.Series("unknown", index=result.index))) if target_tf == "M5" else pd.Series("unknown", index=result.index)

    result["htf_bullish_count"] = sum(
        d.astype(int) for d in [d1_dir.eq("bullish"), h4_dir.eq("bullish"), h1_dir.eq("bullish")]
    )
    result["htf_bearish_count"] = sum(
        d.astype(int) for d in [d1_dir.eq("bearish"), h4_dir.eq("bearish"), h1_dir.eq("bearish")]
    )
    result["htf_alignment"] = np.select(
        [result["htf_bullish_count"] >= 2, result["htf_bearish_count"] >= 2],
        ["bullish", "bearish"],
        default="mixed",
    )

    result["higher_timeframe_agreement"] = np.select(
        [
            target_dir.eq("bullish") & result["htf_alignment"].eq("bullish"),
            target_dir.eq("bearish") & result["htf_alignment"].eq("bearish"),
        ],
        ["aligned", "aligned"],
        default=np.where(target_dir.eq("unknown"), "unknown", "not_aligned"),
    )

    # A lower timeframe counter-direction can be a pullback/correction candidate, not an automatic reversal.
    result["lower_tf_counter_move"] = "none"
    if target_tf == "M5":
        result.loc[m15_dir.eq("bearish") & target_dir.eq("bullish"), "lower_tf_counter_move"] = "bearish_pullback"
        result.loc[m15_dir.eq("bullish") & target_dir.eq("bearish"), "lower_tf_counter_move"] = "bullish_pullback"

    score_cols = [c for c in ("H1_confluence_score", "H4_confluence_score", "D1_confluence_score") if c in result.columns]
    if score_cols:
        result["htf_mean_score"] = result[score_cols].mean(axis=1, skipna=True)
    else:
        result["htf_mean_score"] = np.nan

    # Explicit conflict state across higher timeframes.
    result["mtf_conflict"] = (result["htf_bullish_count"] > 0) & (result["htf_bearish_count"] > 0)
    result["mtf_context_state"] = np.select(
        [result["mtf_conflict"], result["htf_alignment"].eq("bullish"), result["htf_alignment"].eq("bearish")],
        ["conflicted", "bullish", "bearish"],
        default="mixed",
    )

    return result


def build_mtf_context(
    scoring_paths: dict[str, Path],
    output_path: Path,
    target_tf: str,
) -> Path:
    frames = {tf: _load(path) for tf, path in scoring_paths.items() if path.exists()}
    result = build_mtf_context_frame(frames, target_tf)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multi-timeframe descriptive context from scoring datasets.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/scoring"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/mtf_context"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {tf: args.input_dir / f"XAUUSD_{tf}_scoring.parquet" for tf in TIMEFRAMES}
    for tf in TIMEFRAMES:
        if not paths[tf].exists():
            print(f"{tf}: SKIP (missing scoring dataset)")
            continue
        out = args.output_dir / f"XAUUSD_{tf}_mtf_context.parquet"
        build_mtf_context(paths, out, tf)
        print(f"{tf}: MTF_CONTEXT_ROWS={len(pd.read_parquet(out)):,} -> {out.resolve()}")


if __name__ == "__main__":
    main()
