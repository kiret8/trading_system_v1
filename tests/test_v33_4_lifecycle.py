import pandas as pd
from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33

def bars(ts, closes):
    return pd.DataFrame({"timestamp":pd.to_datetime(ts,utc=True),"open":closes,"high":[x+1 for x in closes],"low":[x-1 for x in closes],"close":closes})

def test_lifecycle_keeps_stage_history():
    ts=["2025-01-01 00:00:00Z","2025-01-01 00:15:00Z","2025-01-01 00:30:00Z","2025-01-01 00:45:00Z"]
    h4=bars([ts[0]],[100]); h1=bars([ts[0]],[100]); m15=bars(ts,[100,99,101,102]); m5=bars([ts[2],ts[3]],[101,103])
    z=pd.DataFrame({"timestamp":pd.to_datetime([ts[0]],utc=True),"zone_type":["demand"],"proximal":[100.5],"distal":[99.0]})
    pa=pd.DataFrame({"timestamp":pd.to_datetime([ts[3]],utc=True),"direction":["bullish"],"event":["BULLISH_ENGULFING"]})
    o=StrategyOrchestratorV33(); lf,tp=o.supply_demand(h1,m15,m5,z,pa_m5=pa)
    stages=[x.stage for x in lf]
    assert stages==["context","setup","confirmation","execution"]
    assert len({x.setup_id for x in lf})==1
    assert len(tp)==1

def test_raw_candle_color_is_not_a_trigger():
    ts=["2025-01-01 00:00:00Z","2025-01-01 00:15:00Z"]
    h1=bars([ts[0]],[100]); m15=bars(ts,[100,101]); m5=bars([ts[1]],[102])
    z=pd.DataFrame({"timestamp":pd.to_datetime([ts[0]],utc=True),"zone_type":["demand"],"proximal":[100.5],"distal":[99.0]})
    o=StrategyOrchestratorV33(); lf,tp=o.supply_demand(h1,m15,m5,z)
    assert lf[-1].stage=="confirmation" and len(tp)==0
