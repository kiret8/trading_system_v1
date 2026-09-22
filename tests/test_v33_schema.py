import pandas as pd
from trading_system.strategy_v33.utils import make_setup_id, direction_from_ohlc
from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33

def test_setup_id_stable():
    a=make_setup_id("smc","bullish",pd.Timestamp("2026-01-01",tz="UTC"),"x")
    b=make_setup_id("smc","bullish",pd.Timestamp("2026-01-01",tz="UTC"),"x")
    assert a==b

def test_risk_cap():
    StrategyOrchestratorV33(risk_fraction=0.01)
    try:
        StrategyOrchestratorV33(risk_fraction=0.0101)
        raise AssertionError("expected cap")
    except ValueError:
        pass

def test_direction_requires_body():
    r=pd.Series({"open":1.0,"high":2.0,"low":1.0,"close":1.2})
    assert direction_from_ohlc(r) is None
    r["close"]=1.9
    assert direction_from_ohlc(r)=="bullish"
