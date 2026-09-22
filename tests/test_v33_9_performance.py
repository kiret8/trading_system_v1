
import pandas as pd
from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33


def _bars(n=200):
    ts=pd.date_range("2025-01-01", periods=n, freq="5min", tz="UTC")
    return pd.DataFrame({"timestamp":ts,"open":100.0,"high":101.0,"low":99.0,"close":100.0})


def test_bar_index_window_is_bounded():
    o=StrategyOrchestratorV33(); df=_bars(); idx=o._bar_index(df)
    w=idx.window(df.timestamp.iloc[50], 12)
    assert len(w)==12
    assert w.timestamp.iloc[0] == df.timestamp.iloc[50]


def test_signal_index_exact_timestamp():
    o=StrategyOrchestratorV33(); df=_bars(5)
    ev=pd.DataFrame({"timestamp":[df.timestamp.iloc[2]],"event":["BOS"],"direction":["bullish"]})
    sig=o._signal_index(ev)
    assert sig.matches(df.timestamp.iloc[2], "bullish", {"BOS"})
    assert not sig.matches(df.timestamp.iloc[2], "bearish", {"BOS"})
