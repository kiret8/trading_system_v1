from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from .david_paul import detect_david_paul_reverse_divergence
from .price_action import detect_price_action_candidates
from .regular_divergence import detect_regular_divergence_reversals
from .smc import detect_smc_candidates
from .supply_demand import detect_supply_demand_retests
from .trendline import detect_trendline_breaks

TARGET = ("M15", "M5")


def load(path: Path) -> pd.DataFrame:
    x = pd.read_parquet(path)
    x["timestamp"] = pd.to_datetime(x["timestamp"], utc=True, errors="raise")
    return x.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)


def run_one(input_dir: Path, tf: str) -> pd.DataFrame:
    bars = load(input_dir / f"XAUUSD_{tf}.parquet")
    parts=[]
    trend = input_dir / "trendlines" / f"XAUUSD_{tf}_trendlines.parquet"
    if trend.exists(): parts.append(detect_trendline_breaks(bars, load(trend)))
    smc = input_dir / "smc" / f"XAUUSD_{tf}_smc.parquet"
    if smc.exists(): parts.append(detect_smc_candidates(load(smc)))
    retest = input_dir / "zone_retests" / f"XAUUSD_{tf}_retest.parquet"
    if retest.exists(): parts.append(detect_supply_demand_retests(load(retest)))
    pa = input_dir / "price_action" / f"XAUUSD_{tf}_price_action.parquet"
    if pa.exists(): parts.append(detect_price_action_candidates(load(pa)))
    else: parts.append(detect_price_action_candidates(bars))
    div = input_dir / "divergence" / f"XAUUSD_{tf}_divergence.parquet"
    if div.exists():
        div_df=load(div)
        parts.append(detect_regular_divergence_reversals(div_df))
    parts.append(detect_david_paul_reverse_divergence(bars, timeframe=tf))
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if out.empty:
        return out
    out["timeframe"] = tf
    return out.sort_values(["timestamp","strategy_id","direction"]).reset_index(drop=True)


def main() -> None:
    p=argparse.ArgumentParser(description="Independent strategy candidate scan; no scoring, risk sizing or order execution.")
    p.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--output-dir", type=Path, default=Path("data/processed/strategies"))
    a=p.parse_args(); a.output_dir.mkdir(parents=True, exist_ok=True)
    for tf in TARGET:
        out=run_one(a.input_dir, tf)
        dest=a.output_dir/f"XAUUSD_{tf}_strategy_candidates.parquet"
        out.to_parquet(dest,index=False)
        counts=out["strategy_id"].value_counts().to_dict() if not out.empty else {}
        print(f"{tf}: STRATEGY_CANDIDATES={len(out):,} COUNTS={counts} -> {dest.resolve()}")

if __name__ == "__main__": main()
