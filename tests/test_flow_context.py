from pathlib import Path

import pandas as pd

from trading_system.analysis.flow_context import build_flow_context


def _frames():
    ts = pd.date_range("2025-01-01", periods=3, freq="h", tz="UTC")
    base = pd.DataFrame({"timestamp": ts, "open": [1, 2, 3], "high": [2, 3, 4], "low": [0, 1, 2], "close": [1.5, 2.5, 3.5], "is_complete": True})
    vol = pd.DataFrame({"timestamp": ts, "relative_volume_20": [0, 1, 2], "delta_proxy": [0, 10, -4]})
    prof = pd.DataFrame({"timestamp": ts, "prev_poc": [None, 2.0, 3.0], "prev_va_low": [None, 1.0, 2.0], "prev_va_high": [None, 3.0, 4.0], "inside_prev_value_area": [False, True, True]})
    return base, vol, prof


def test_flow_context_join_is_one_to_one(tmp_path: Path, monkeypatch):
    base, vol, prof = _frames()
    lookup = {"b.parquet": base, "v.parquet": vol, "p.parquet": prof}
    monkeypatch.setattr(pd, "read_parquet", lambda path: lookup[Path(path).name].copy())
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, path, index=False: None)
    result = build_flow_context(tmp_path / "b.parquet", tmp_path / "v.parquet", tmp_path / "p.parquet", tmp_path / "flow.parquet")
    assert result == tmp_path / "flow.parquet"


def test_flow_context_value_area_position(tmp_path: Path, monkeypatch):
    ts = pd.date_range("2025-01-01", periods=1, freq="h", tz="UTC")
    frames = {
        "b.parquet": pd.DataFrame({"timestamp": ts, "open": [5], "high": [6], "low": [4], "close": [5], "is_complete": [True]}),
        "v.parquet": pd.DataFrame({"timestamp": ts, "relative_volume_20": [1.0], "delta_proxy": [0.0]}),
        "p.parquet": pd.DataFrame({"timestamp": ts, "prev_poc": [5.0], "prev_va_low": [4.0], "prev_va_high": [4.5], "inside_prev_value_area": [False]}),
    }
    monkeypatch.setattr(pd, "read_parquet", lambda path: frames[Path(path).name].copy())
    captured = {}
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, path, index=False: captured.setdefault("df", self.copy()))
    build_flow_context(tmp_path / "b.parquet", tmp_path / "v.parquet", tmp_path / "p.parquet", tmp_path / "o.parquet")
    assert captured["df"].loc[0, "value_area_position"] == 1
