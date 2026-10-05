import pandas as pd
from trading_system.strategy_v33.context import (
    candle_availability_times,
    context_compatibility,
    context_snapshot,
)
from trading_system.strategy_v33.david_paul_reverse import build_reverse_divergence_setups, find_confirmation, find_execution_trigger, _pivot_pair_reference


def raw(tf, direction=None, n=30):
    freq = {"D1": "1D", "H4": "4h", "H1": "1h"}[tf]
    ts = pd.date_range("2024-01-01", periods=n, freq=freq, tz="UTC")
    close = pd.Series(range(n), dtype=float) + 100
    return pd.DataFrame({"timestamp": ts, "open": close, "high": close+1, "low": close-1, "close": close, "is_complete": True, "structure_direction": direction})


def test_context_is_causal_and_no_forward_fill():
    d1 = raw("D1", "bullish")
    h4 = raw("H4", "bullish")
    h1 = raw("H1", "bullish")
    ts = candle_availability_times(d1.timestamp, "D1")[10]
    snap = context_snapshot(ts, d1=d1, h4=h4, h1=h1)
    assert snap["D1"]["direction"] == "bullish"
    assert context_compatibility(snap, "bullish") == "aligned"
    future_ts = d1.timestamp.iloc[0] - pd.Timedelta(minutes=1)
    snap2 = context_snapshot(future_ts, d1=d1, h4=h4, h1=h1)
    assert snap2["D1"]["available"] is False


def test_every_setup_can_carry_d1_h4_h1_context():
    d1 = raw("D1", "bullish")
    h4 = raw("H4", "bullish")
    h1 = raw("H1", "bullish")
    snap = context_snapshot(h1.timestamp.iloc[5], d1=d1, h4=h4, h1=h1)
    assert set(("D1", "H4", "H1")) <= set(snap)


def test_david_paul_origins_support_h4_or_h1_timeframes():
    # Synthetic flat-to-rising data mainly checks the API contract/timeframe field.
    df = raw("H1", "bullish", n=140)
    out = build_reverse_divergence_setups(df, timeframe="H1")
    assert "setup_tf" in out.columns
    assert all(v == "H1" for v in out["setup_tf"].tolist())


def test_david_paul_reference_is_history_window_independent():
    base_ts = pd.date_range("2024-01-01", periods=300, freq="1h", tz="UTC")
    base = pd.DataFrame({"timestamp": base_ts})
    # Prepending older history shifts the local DataFrame indices while keeping
    # the same pivot timestamps available.
    shifted_ts = pd.date_range("2023-12-20", periods=412, freq="1h", tz="UTC")
    shifted = pd.DataFrame({"timestamp": shifted_ts})

    # Same two pivot timestamps, but at different local DataFrame indices.
    # This mirrors full-history backtests versus finite live MT5 windows.
    pivot_a = pd.Timestamp("2024-01-05T10:00:00Z")
    pivot_b = pd.Timestamp("2024-01-05T22:00:00Z")
    a1 = int(base["timestamp"].searchsorted(pivot_a))
    b1 = int(base["timestamp"].searchsorted(pivot_b))
    a2 = int(shifted["timestamp"].searchsorted(pivot_a))
    b2 = int(shifted["timestamp"].searchsorted(pivot_b))

    ref1 = _pivot_pair_reference("H1", base, a1, b1, "LH")
    ref2 = _pivot_pair_reference("H1", shifted, a2, b2, "LH")

    assert (a1, b1) != (a2, b2)
    assert ref1 == ref2


def _ohlc(start="2024-01-01", n=12, freq="5min"):
    ts = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    close = pd.Series(range(n), dtype=float) + 100
    return pd.DataFrame({
        "timestamp": ts,
        "open": close,
        "high": close + 1,
        "low": close - 1,
        "close": close + 0.5,
        "is_complete": True,
    })


def test_trendline_break_receives_all_mtf_context(monkeypatch):
    import trading_system.strategy_v33.orchestrator as orch_mod
    from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33

    origin_ts = pd.Timestamp("2024-01-01T00:00:00Z")
    trend = pd.DataFrame([{
        "timestamp": origin_ts,
        "is_break": True,
        "break_direction": "bullish",
        "touch_count": 3,
    }])
    pa15 = pd.DataFrame([{
        "timestamp": origin_ts + pd.Timedelta(minutes=15),
        "direction": "bullish",
        "event": "ENGULF",
    }])
    smc15 = pd.DataFrame(columns=["timestamp", "direction", "event"])
    st15 = pa15.copy()
    pa5 = pd.DataFrame([{
        "timestamp": origin_ts + pd.Timedelta(minutes=35),
        "direction": "bullish",
        "event": "ENGULF",
    }])

    monkeypatch.setattr(orch_mod, "build_trendline_origins", lambda *_args, **_kwargs: pd.DataFrame([{
        "timestamp": origin_ts,
        "timeframe": "H1",
        "direction": "bullish",
        "event": "trendline_break",
        "reference": "test",
        "touches": 3,
    }]))

    base = _ohlc(n=12)
    ctx_d1 = _ohlc(freq="1D", n=3)
    ctx_h4 = _ohlc(freq="4h", n=3)
    ctx_h1 = _ohlc(freq="1h", n=3)
    out, plans = StrategyOrchestratorV33().trendline_break(
        base, base, base,
        d1=ctx_d1, h4=ctx_h4,
        trend_h1=trend, trend_m15=None,
        pa_m15=pa15, pa_m5=pa5, smc_m15=smc15,
        structure_m15=st15,
    )
    context_rows = [r for r in out if r.stage == "context"]
    assert context_rows
    assert context_rows[0].metadata["context_roles"] == "D1=macro_context;H4=directional_bias;H1=setup_context"
    assert plans


def test_price_action_receives_all_mtf_context(monkeypatch):
    import trading_system.strategy_v33.orchestrator as orch_mod
    from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33

    origin_ts = pd.Timestamp("2024-01-01T00:00:00Z")
    pa_h1 = pd.DataFrame([{
        "timestamp": origin_ts,
        "direction": "bullish",
        "event": "ENGULF",
    }])
    pa15 = pd.DataFrame([{
        "timestamp": origin_ts + pd.Timedelta(hours=1),
        "direction": "bullish",
        "event": "ENGULF",
    }])
    smc15 = pd.DataFrame(columns=["timestamp", "direction", "event"])
    st15 = pa15.copy()
    pa5 = pd.DataFrame([{
        "timestamp": origin_ts + pd.Timedelta(hours=1, minutes=20),
        "direction": "bullish",
        "event": "ENGULF",
    }])

    base = _ohlc(n=36)
    ctx_d1 = _ohlc(freq="1D", n=3)
    ctx_h4 = _ohlc(freq="4h", n=3)
    ctx_h1 = _ohlc(freq="1h", n=3)
    out, plans = StrategyOrchestratorV33().price_action(
        base, base, base,
        d1=ctx_d1, h4=ctx_h4,
        pa_h1=pa_h1, pa_m15=pa15, pa_m5=pa5,
        smc_m15=smc15, structure_m15=st15,
    )
    context_rows = [r for r in out if r.stage == "context"]
    assert context_rows
    assert context_rows[0].metadata["context_roles"] == "D1=macro_context;H4=directional_bias;H1=setup_context"
    assert plans
