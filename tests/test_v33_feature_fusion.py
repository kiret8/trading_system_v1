from __future__ import annotations
from pathlib import Path
import pandas as pd
from trading_system.strategy_v33.feature_fusion import event_flags, normalize_zone_table, merge_bar_features


def test_event_flags_are_causal_exact_timestamp():
    e=pd.DataFrame({"timestamp":pd.to_datetime(["2026-01-01T00:15Z"]),"event":["BOS"],"direction":["bullish"],"strength":["strong"]})
    out=event_flags(e,prefix="smc_event_")
    assert bool(out.loc[0,"smc_event_bos"])
    assert bool(out.loc[0,"smc_event_bullish"])


def test_zone_normalization_created_at():
    z=pd.DataFrame({"created_at":["2026-01-01T00:00Z"],"zone_type":["demand"],"proximal":[100.0],"distal":[99.0]})
    out=normalize_zone_table(z)
    assert "timestamp" in out.columns
    assert out.loc[0,"zone_type"]=="demand"


def test_merge_bar_features_never_uses_future_rows():
    base=pd.DataFrame({"timestamp":pd.to_datetime(["2026-01-01T00:00Z","2026-01-01T00:05Z"]),"open":[1,2],"high":[2,3],"low":[0,1],"close":[1,2]})
    feat=pd.DataFrame({"timestamp":pd.to_datetime(["2026-01-01T00:05Z"]),"value":[7]})
    out=merge_bar_features(base,[("f_",feat)])
    assert pd.isna(out.loc[0,"f_value"])
    assert out.loc[1,"f_value"]==7
