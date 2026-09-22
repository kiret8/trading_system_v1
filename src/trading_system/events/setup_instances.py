from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import argparse
import hashlib
import pandas as pd


BAR_MINUTES = {"M5": 5, "M15": 15}


@dataclass(frozen=True)
class InstanceConfig:
    timeframe: str
    max_gap_bars: int = 1
    max_gap_multiplier: float = 1.5

    @property
    def max_gap_minutes(self) -> float:
        return BAR_MINUTES[self.timeframe] * self.max_gap_bars * self.max_gap_multiplier


def _load(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    x = pd.read_parquet(path).copy()
    if "timestamp" not in x.columns:
        raise ValueError("candidate file must contain timestamp")
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    return x.sort_values(["strategy_id", "direction", "timestamp"]).reset_index(drop=True)


def _stable_id(strategy_id: str, direction: str, start: pd.Timestamp) -> str:
    raw = f"{strategy_id}|{direction}|{start.isoformat()}".encode()
    digest = hashlib.sha1(raw).hexdigest()[:12]
    return f"{strategy_id}:{direction}:{start.strftime('%Y%m%dT%H%M%S')}:{digest}"


def build_setup_instances(candidates: pd.DataFrame, *, timeframe: str, max_gap_bars: int = 1) -> pd.DataFrame:
    if timeframe not in BAR_MINUTES:
        raise ValueError(f"unsupported timeframe: {timeframe}")
    if candidates.empty:
        return pd.DataFrame(columns=[
            "setup_instance_id", "strategy_id", "direction", "timeframe",
            "setup_start", "setup_end", "trigger_timestamp", "last_confirmation_timestamp",
            "candidate_rows", "unique_primary_evidence", "max_evidence_strength", "min_evidence_strength",
            "entry_ready_review_rows", "wait_confirmation_rows", "duration_minutes"
        ])

    x = candidates.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    for c in ("evidence_strength",):
        x[c] = pd.to_numeric(x.get(c, 0.0), errors="coerce").fillna(0.0)
    for c in ("primary_evidence", "entry_state", "trigger_ready"):
        if c not in x.columns:
            x[c] = "" if c != "trigger_ready" else False
    x["trigger_ready"] = x["trigger_ready"].fillna(False).astype(bool)
    x = x.sort_values(["strategy_id", "direction", "timestamp"]).reset_index(drop=True)

    threshold = pd.Timedelta(minutes=BAR_MINUTES[timeframe] * max_gap_bars)
    rows: list[dict] = []

    for (strategy_id, direction), grp in x.groupby(["strategy_id", "direction"], sort=False, dropna=False):
        current = []
        prev_ts: pd.Timestamp | None = None
        for _, r in grp.iterrows():
            ts = pd.Timestamp(r["timestamp"])
            if prev_ts is None or ts - prev_ts <= threshold:
                current.append(r)
            else:
                rows.append(_finalize(current, str(strategy_id), str(direction), timeframe))
                current = [r]
            prev_ts = ts
        if current:
            rows.append(_finalize(current, str(strategy_id), str(direction), timeframe))

    return pd.DataFrame(rows).sort_values(["trigger_timestamp", "strategy_id", "direction"]).reset_index(drop=True)


def _finalize(rows: list[pd.Series], strategy_id: str, direction: str, timeframe: str) -> dict:
    ts = pd.to_datetime([r["timestamp"] for r in rows], utc=True)
    start, end = ts.min(), ts.max()
    strengths = pd.to_numeric([r.get("evidence_strength", 0.0) for r in rows], errors="coerce")
    evidences = sorted({str(r.get("primary_evidence", "")) for r in rows if str(r.get("primary_evidence", ""))})
    states = [str(r.get("entry_state", "")) for r in rows]
    ready = int(sum(s == "ENTRY_READY_REVIEW" for s in states))
    wait = int(sum(s == "WAIT_CONFIRMATION" for s in states))
    return {
        "setup_instance_id": _stable_id(strategy_id, direction, start),
        "strategy_id": strategy_id,
        "direction": direction,
        "timeframe": timeframe,
        "setup_start": start,
        "setup_end": end,
        "trigger_timestamp": start,
        "last_confirmation_timestamp": end,
        "candidate_rows": len(rows),
        "unique_primary_evidence": "|".join(evidences),
        "max_evidence_strength": float(strengths.max()) if len(strengths) else 0.0,
        "min_evidence_strength": float(strengths.min()) if len(strengths) else 0.0,
        "entry_ready_review_rows": ready,
        "wait_confirmation_rows": wait,
        "duration_minutes": float((end - start).total_seconds() / 60.0),
    }


def run(processed_dir: Path, output_dir: Path, timeframe: str) -> Path:
    candidates = _load(processed_dir / "strategies" / f"XAUUSD_{timeframe}_strategy_candidates.parquet")
    out = build_setup_instances(candidates, timeframe=timeframe)
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / f"XAUUSD_{timeframe}_setup_instances.parquet"
    out.to_parquet(dest, index=False)
    return dest


def main() -> None:
    p = argparse.ArgumentParser(description="Consolidate repeated strategy candidate bars into unique setup instances.")
    p.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--output-dir", type=Path, default=Path("data/processed/setup_instances"))
    args = p.parse_args()
    for tf in ("M15", "M5"):
        dest = run(args.input_dir, args.output_dir, tf)
        x = pd.read_parquet(dest)
        counts = x["strategy_id"].value_counts().to_dict() if not x.empty else {}
        print(f"{tf}: SETUP_INSTANCES={len(x):,} COUNTS={counts} -> {dest.resolve()}")


if __name__ == "__main__":
    main()
