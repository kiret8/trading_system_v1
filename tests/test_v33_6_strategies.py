import pandas as pd
from trading_system.strategy_v33.trendline_strategy import build_trendline_origins
from trading_system.strategy_v33.price_action_strategy import build_pa_origins
from trading_system.strategy_v33.david_paul_reverse import stochastic_1433

def bars(n=140):
    ts=pd.date_range("2024-01-01",periods=n,freq="15min",tz="UTC")
    base=100+pd.Series(range(n),dtype=float)*0.05
    return pd.DataFrame({"timestamp":ts,"open":base,"high":base+0.2,"low":base-0.2,"close":base+0.1,"is_complete":True})

def test_trendline_requires_three_touches():
    df=pd.DataFrame([{"timestamp":pd.Timestamp("2024-01-01",tz="UTC"),"event":"trendline_break","direction":"bullish","touch_count":2},{"timestamp":pd.Timestamp("2024-01-01 01:00",tz="UTC"),"event":"trendline_break","direction":"bullish","touch_count":3}])
    out=build_trendline_origins(trend_m15=df)
    assert len(out)==1 and int(out.iloc[0].touches)==3

def test_price_action_pattern_origin():
    pa=pd.DataFrame([{"timestamp":pd.Timestamp("2024-01-01",tz="UTC"),"event":"bullish_engulfing","direction":"bullish"}])
    out=build_pa_origins(pa_m15=pa)
    assert len(out)==1 and out.iloc[0].direction=="bullish"

def test_stochastic_1433_is_available_after_warmup():
    df=bars()
    out=stochastic_1433(df)
    assert out.stoch_k.notna().sum()>0 and out.stoch_d.notna().sum()>0
