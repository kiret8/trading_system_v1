
import pandas as pd
from trading_system.analysis.zone_retest_fast import annotate_zone_retests_fast

def test_fast_retest_finds_touch_after_creation():
    bars=pd.DataFrame({'timestamp':pd.to_datetime(['2025-01-01T00:00:00Z','2025-01-01T00:01:00Z','2025-01-01T00:02:00Z']), 'high':[10,12,10], 'low':[9,10.5,8], 'close':[9.5,11,8.5]})
    zones=pd.DataFrame({'created_at':[pd.Timestamp('2024-12-31T23:59:00Z')], 'zone_type':['demand'], 'proximal':[10.0], 'distal':[9.0], 'strength':['strong'], 'evidence_score':[80], 'fresh':[True]})
    out=annotate_zone_retests_fast(bars,zones)
    assert len(out)>=1 and out.iloc[0]['retest_number']==1

def test_fast_retest_ignores_pre_creation_bars():
    bars=pd.DataFrame({'timestamp':pd.to_datetime(['2025-01-01T00:00:00Z','2025-01-01T00:01:00Z']), 'high':[11,11], 'low':[9,9], 'close':[10,10]})
    zones=pd.DataFrame({'created_at':[pd.Timestamp('2025-01-01T00:00:30Z')], 'zone_type':['demand'], 'proximal':[10.0], 'distal':[9.0], 'strength':['strong'], 'evidence_score':[80], 'fresh':[True]})
    out=annotate_zone_retests_fast(bars,zones)
    assert len(out)==1 and out.iloc[0]['timestamp']==pd.Timestamp('2025-01-01T00:01:00Z')
