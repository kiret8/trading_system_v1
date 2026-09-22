import numpy as np
import pandas as pd

from trading_system.strategies.david_paul import detect_david_paul_reverse_divergence
from trading_system.strategies.price_action import detect_price_action_candidates
from trading_system.strategies.supply_demand import detect_supply_demand_retests
from trading_system.strategies.trendline import detect_trendline_breaks
from trading_system.strategies.smc import detect_smc_candidates


def bars(n=140):
    ts=pd.date_range('2025-01-01', periods=n, freq='5min', tz='UTC')
    close=100+np.sin(np.linspace(0,20,n))*3+np.linspace(0,2,n)
    return pd.DataFrame({'timestamp':ts,'open':close,'high':close+0.5,'low':close-0.5,'close':close,'is_complete':True})


def test_strategy_ids_are_independent():
    pa=detect_price_action_candidates(bars())
    assert set(pa.columns) >= {'strategy_id','direction','candidate'}


def test_sd_retest_strategy_stands_alone():
    r=pd.DataFrame([{'timestamp':'2025-01-01T01:00:00Z','zone_type':'demand','rejection_after_touch':True,'zone_evidence_score':82,'retest_number':1,'zone_fresh_before_retest':True}])
    out=detect_supply_demand_retests(r)
    assert out.loc[0,'strategy_id']=='supply_demand_retest'
    assert out.loc[0,'direction']=='long'


def test_smc_strategy_stands_alone():
    e=pd.DataFrame([{'timestamp':'2025-01-01T01:00:00Z','event':'LIQUIDITY_SWEEP','direction':'bullish','strength':'strong'}])
    out=detect_smc_candidates(e)
    assert out.loc[0,'strategy_id']=='smc_continuation'
    assert bool(out.loc[0,'trigger_ready'])


def test_trendline_break_needs_signed_line_value():
    b=bars(3)
    lines=pd.DataFrame([
        {'timestamp':b.loc[0,'timestamp'],'trendline_kind':'resistance','touches':3,'strength':80,'line_value':100.0},
        {'timestamp':b.loc[2,'timestamp'],'trendline_kind':'resistance','touches':3,'strength':80,'line_value':100.0},
    ])
    b.loc[0,'close']=99.0; b.loc[1,'close']=99.5; b.loc[2,'close']=101.0
    out=detect_trendline_breaks(b,lines,min_touches=3)
    assert len(out)>=1
    assert out.iloc[-1]['direction']=='long'


def test_david_paul_reverse_divergence_only_m15_m5():
    out=detect_david_paul_reverse_divergence(bars(), timeframe='H1')
    assert out.empty
