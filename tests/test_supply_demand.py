import pandas as pd
from trading_system.analysis.supply_demand import detect_zones, annotate_zones

def frame(rows, with_volume=False):
    cols = ["timestamp", "open", "high", "low", "close"]
    if with_volume: cols.append("tick_volume")
    return pd.DataFrame(rows, columns=cols)

def seed_rows(with_volume=False):
    rows=[]
    for i in range(20):
        rows.append([f"2025-01-01T00:{i:02d}:00Z",100,101,99,100.2] + ([100] if with_volume else []))
    rows += [
        ["2025-01-01T00:20:00Z",100.2,100.5,99.5,99.8] + ([110] if with_volume else []),
        ["2025-01-01T00:21:00Z",100,104.5,99.8,104] + ([300] if with_volume else []),
        ["2025-01-01T00:22:00Z",103.5,104,102,103.2] + ([120] if with_volume else []),
    ]
    return rows

def test_demand_zone_requires_opposite_origin_and_displacement():
    zones = detect_zones(frame(seed_rows()))
    assert zones and zones[-1].zone_type == "demand"
    assert zones[-1].origin_timestamp == pd.Timestamp("2025-01-01T00:20:00Z")

def test_zone_annotation_tracks_freshness_and_touch_count():
    df=frame(seed_rows())
    out=annotate_zones(df, detect_zones(df))
    assert not out.empty and {"fresh","touch_count","active"}.issubset(out.columns)

def test_volume_can_increase_evidence_score():
    zones=detect_zones(frame(seed_rows(True), with_volume=True))
    assert zones and zones[-1].evidence_score >= 70

def test_incomplete_bars_are_excluded():
    df=frame(seed_rows())
    df["is_complete"]=True
    df.loc[df.index[-2:], "is_complete"]=False
    zones=detect_zones(df)
    assert not any(z.created_at >= pd.Timestamp("2025-01-01T00:21:00Z") for z in zones)
