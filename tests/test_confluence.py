import pandas as pd

from trading_system.analysis import confluence


def test_confluence_is_causal_and_preserves_base_rows(monkeypatch, tmp_path):
    ts = pd.date_range("2025-01-01", periods=8, freq="5min", tz="UTC")
    base = pd.DataFrame({"timestamp": ts, "open": [1,2,3,4,5,6,7,8], "high": [2,3,4,5,6,7,8,9], "low": [0,1,2,3,4,5,6,7], "close": [1.5,2.5,3.5,4.5,5.5,6.5,7.5,8.5], "is_complete": True})
    structure = pd.DataFrame({"timestamp": [ts[1], ts[4]], "event": ["BOS","CHoCH"], "direction": ["bullish","bearish"], "level": [2.0,5.0], "strength": ["normal","strong"], "protected_high": [None,6.0], "protected_low": [1.0,None]})
    smc = pd.DataFrame({"timestamp": [ts[3]], "event": ["FVG"], "direction": ["bullish"], "level": [3.0], "strength": ["normal"]})
    pa = pd.DataFrame({"timestamp": ts, "bullish_rejection": [False]*8, "bearish_rejection": [False]*8, "strong_body": [False]*8, "engulfing_bullish": [False]*8, "engulfing_bearish": [False]*8, "close_location": [0.5]*8})
    flow = pd.DataFrame({"timestamp": ts, "relative_volume_20": [1.0]*8, "prev_poc": [None]*8})
    sd = pd.DataFrame({"created_at": [ts[2]], "zone_type": ["demand"], "proximal": [3.0], "distal": [2.0], "fresh": [True], "active": [True]})
    frames = {
        tmp_path / "base.parquet": base,
        tmp_path / "structure.parquet": structure,
        tmp_path / "smc.parquet": smc,
        tmp_path / "pa.parquet": pa,
        tmp_path / "sd.parquet": sd,
        tmp_path / "flow.parquet": flow,
    }
    for p in frames: p.touch()
    saved = {}
    monkeypatch.setattr(pd, "read_parquet", lambda path: frames[path] if path in frames else saved[path])
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, path, index=False: saved.__setitem__(path, self.copy()))

    out = tmp_path / "out.parquet"
    confluence.build_confluence(
        frames[tmp_path / "base.parquet"].copy() if False else tmp_path / "base.parquet",
        tmp_path / "structure.parquet",
        tmp_path / "smc.parquet",
        tmp_path / "pa.parquet",
        tmp_path / "sd.parquet",
        tmp_path / "flow.parquet",
        out,
    )
    result = saved[out]
    assert len(result) == len(base)
    assert pd.isna(result.loc[0, "structure_event"])
    assert result.loc[1, "structure_event"] == "BOS"
    assert result.loc[4, "structure_event"] == "CHoCH"
    assert pd.isna(result.loc[0, "fundamental_status"])
