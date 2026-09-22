import pandas as pd

from trading_system.strategies.evaluation import _evaluate_frame


def bars(ts):
    return pd.DataFrame({"timestamp": pd.to_datetime(ts, utc=True)})


def test_trendline_candidate_can_be_strategy_ready_without_zone():
    c = pd.DataFrame([{
        "timestamp":"2025-01-01T01:00:00Z","strategy_id":"trendline_break","direction":"long",
        "candidate":True,"trigger_ready":True,"evidence_strength":80,
    }])
    out = _evaluate_frame(c, scoring=pd.DataFrame(), mtf=pd.DataFrame(), retests=pd.DataFrame(), divergence=pd.DataFrame())
    assert out.loc[0,"strategy_state"] == "STRATEGY_READY"


def test_supply_demand_requires_retest():
    c = pd.DataFrame([{
        "timestamp":"2025-01-01T01:00:00Z","strategy_id":"supply_demand_retest","direction":"long",
        "candidate":True,"trigger_ready":True,"evidence_strength":80,
    }])
    r = pd.DataFrame({"timestamp":pd.to_datetime(["2025-01-01T01:00:00Z"],utc=True),"retest_number":[1]})
    s = pd.DataFrame({"timestamp":pd.to_datetime(["2025-01-01T01:00:00Z"],utc=True),"location_near_zone":[True]})
    out = _evaluate_frame(c, scoring=s, mtf=pd.DataFrame(), retests=r, divergence=pd.DataFrame())
    assert out.loc[0,"strategy_state"] == "STRATEGY_READY"


def test_reversal_requires_location_and_structure():
    c = pd.DataFrame([{
        "timestamp":"2025-01-01T01:00:00Z","strategy_id":"regular_divergence_reversal","direction":"long",
        "candidate":True,"trigger_ready":True,"evidence_strength":80,
    }])
    s = pd.DataFrame({"timestamp":pd.to_datetime(["2025-01-01T01:00:00Z"],utc=True),"location_near_zone":[True],"structure_direction":["bullish"]})
    out = _evaluate_frame(c, scoring=s, mtf=pd.DataFrame(), retests=pd.DataFrame(), divergence=pd.DataFrame())
    assert out.loc[0,"strategy_state"] == "STRATEGY_READY"
