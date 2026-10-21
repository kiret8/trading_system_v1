import pandas as pd
from trading_system.strategy_v33.trendline_strategy import build_trendline_origins
from trading_system.strategy_v33.price_action_strategy import build_pa_origins
from trading_system.strategy_v33.david_paul_reverse import (
    build_reverse_divergence_setups,
    stochastic_1433,
)

def bars(n=140):
    ts=pd.date_range("2024-01-01",periods=n,freq="15min",tz="UTC")
    base=100+pd.Series(range(n),dtype=float)*0.05
    return pd.DataFrame({"timestamp":ts,"open":base,"high":base+0.2,"low":base-0.2,"close":base+0.1,"is_complete":True})

def test_trendline_requires_three_touches():
    df=pd.DataFrame([{"timestamp":pd.Timestamp("2024-01-01",tz="UTC"),"event":"trendline_break","direction":"bullish","touch_count":2},{"timestamp":pd.Timestamp("2024-01-01 01:00",tz="UTC"),"event":"trendline_break","direction":"bullish","touch_count":3}])
    out=build_trendline_origins(trend_m15=df)
    assert len(out)==1 and int(out.iloc[0].touches)==3

def test_trendline_diagnostics_do_not_change_origins():
    df=pd.DataFrame([{"timestamp":pd.Timestamp("2024-01-01",tz="UTC"),"event":"trendline_break","direction":"bullish","touch_count":2},{"timestamp":pd.Timestamp("2024-01-01 01:00",tz="UTC"),"event":"trendline_break","direction":"bullish","touch_count":3}])
    diagnostics=[]
    ordinary=build_trendline_origins(trend_m15=df)
    observed=build_trendline_origins(trend_m15=df,diagnostics=diagnostics)
    pd.testing.assert_frame_equal(ordinary,observed)
    assert any(row["stage"]=="valid_origin" and row["status"]=="rejected" for row in diagnostics)
    assert any(row["stage"]=="valid_origin" and row["status"]=="accepted" for row in diagnostics)

def test_price_action_pattern_origin():
    pa=pd.DataFrame([{"timestamp":pd.Timestamp("2024-01-01",tz="UTC"),"event":"bullish_engulfing","direction":"bullish"}])
    out=build_pa_origins(pa_m15=pa)
    assert len(out)==1 and out.iloc[0].direction=="bullish"

def test_price_action_diagnostics_do_not_change_origins():
    h1=bars(20).copy()
    h1["timestamp"]=pd.date_range("2024-01-01",periods=len(h1),freq="1h",tz="UTC")
    ts=h1.timestamp.iloc[-1]
    pa=pd.DataFrame([{"timestamp":ts,"event":"bullish_engulfing","direction":"bullish"}])
    d1=pd.DataFrame([{"timestamp":h1.timestamp.iloc[0],"open":100.0,"high":101.0,"low":float(h1.low.iloc[-1]),"close":100.5}])
    diagnostics=[]
    ordinary=build_pa_origins(pa_h1=pa,d1=d1,h1=h1)
    observed=build_pa_origins(pa_h1=pa,d1=d1,h1=h1,diagnostics=diagnostics)
    pd.testing.assert_frame_equal(ordinary,observed)
    assert any(row["stage"]=="candidate" for row in diagnostics)

def test_david_paul_diagnostics_do_not_change_origins():
    frame=bars(140)
    diagnostics=[]
    ordinary=build_reverse_divergence_setups(frame,timeframe="H1")
    observed=build_reverse_divergence_setups(frame,timeframe="H1",diagnostics=diagnostics)
    pd.testing.assert_frame_equal(ordinary,observed)

def test_stochastic_1433_is_available_after_warmup():
    df=bars()
    out=stochastic_1433(df)
    assert out.stoch_k.notna().sum()>0 and out.stoch_d.notna().sum()>0

def test_explicit_trendline_diagnostics_emit_one_keyed_acceptance():
    ts = pd.Timestamp("2024-01-01", tz="UTC")
    df = pd.DataFrame(
        [{"timestamp": ts, "event": "trendline_break", "direction": "bullish", "touch_count": 3}]
    )
    diagnostics = []

    out = build_trendline_origins(trend_m15=df, diagnostics=diagnostics)

    accepted = [
        row for row in diagnostics
        if row.get("stage") == "valid_origin" and row.get("status") == "accepted"
    ]
    candidates = [row for row in diagnostics if row.get("stage") == "candidate"]

    assert len(out) == 1
    assert len(accepted) == 1
    assert len(candidates) == 1
    assert accepted[0]["setup_id"] == candidates[0]["setup_id"]
    assert accepted[0]["setup_id"]
    assert accepted[0]["reason"] == "valid_trendline_break"


def test_rejected_explicit_trendline_diagnostic_retains_setup_id():
    ts = pd.Timestamp("2024-01-01", tz="UTC")
    df = pd.DataFrame(
        [{"timestamp": ts, "event": "trendline_break", "direction": "bullish", "touch_count": 2}]
    )
    diagnostics = []

    out = build_trendline_origins(trend_m15=df, diagnostics=diagnostics)

    rejected = [
        row for row in diagnostics
        if row.get("stage") == "valid_origin" and row.get("status") == "rejected"
    ]
    assert out.empty
    assert len(rejected) == 1
    assert rejected[0]["setup_id"]
    assert rejected[0]["strategy"] == "trendline_break"
    assert rejected[0]["reason"] == "fewer_than_three_touches"

