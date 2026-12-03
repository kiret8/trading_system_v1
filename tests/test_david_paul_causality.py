from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import trading_system.strategy_v33.david_paul_reverse as dp
import trading_system.strategy_v33.orchestrator as orch_module
from trading_system.strategy_v33.orchestrator import StrategyOrchestratorV33


def _ohlc(timestamps: pd.DatetimeIndex) -> pd.DataFrame:
    close = np.full(len(timestamps), 100.0)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "is_complete": True,
        }
    )


def test_pivot_setup_exposes_time_when_second_right_bar_closes(monkeypatch) -> None:
    timestamps = pd.date_range("2026-01-01", periods=110, freq="1h", tz="UTC")
    frame = _ohlc(timestamps)
    frame.loc[30, "low"] = 90.0
    frame.loc[45, "low"] = 95.0

    def fake_stochastic(data: pd.DataFrame) -> pd.DataFrame:
        out = data[["timestamp", "open", "high", "low", "close"]].copy()
        out["stoch_k"] = 50.0
        out["stoch_d"] = 50.0
        out.loc[30, "stoch_k"] = 80.0
        out.loc[45, "stoch_k"] = 20.0
        out["ema89"] = np.linspace(90.0, 101.0, len(out))
        return out

    monkeypatch.setattr(dp, "stochastic_1433", fake_stochastic)
    monkeypatch.setattr(dp, "_pivot_lows", lambda _x, left=2, right=2: [30, 45])
    monkeypatch.setattr(dp, "_pivot_highs", lambda _x, left=2, right=2: [])

    origin_diagnostics = []
    origins = dp.build_reverse_divergence_setups(
        frame,
        timeframe="H1",
        diagnostics=origin_diagnostics,
    )

    scan = next(
        item for item in origin_diagnostics
        if item.get("stage") == "origin_scan_summary"
    )
    assert scan["timeframe"] == "H1"
    assert scan["pivot_lows"] == 2
    assert scan["low_pairs_within_max_gap"] == 1
    assert scan["low_pairs_with_finite_stochastic"] == 1
    assert scan["bullish_divergence_candidates"] == 1
    assert scan["ema89_accepted"] == 1
    assert scan["ema89_rejected"] == 0

    assert len(origins) == 1
    origin = origins.iloc[0]
    assert origin.timestamp == timestamps[45]
    # Pivot is not knowable until the second right-hand H1 bar has closed.
    assert origin.pivot_confirmation_time == timestamps[48]
    assert origin.pivot_confirmation_time > origin.timestamp


def test_m15_confirmation_cannot_use_bar_closing_at_or_before_pivot_confirmation() -> None:
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=8, freq="15min")
    frame = _ohlc(timestamps)
    frame["stoch_k"] = 0.0
    frame["stoch_d"] = 1.0
    # This M15 candle closes exactly when the H1/H4 pivot becomes knowable.
    frame.loc[3, "stoch_k"] = 2.0
    frame.loc[3, "stoch_d"] = 1.0
    available_at = timestamps[4]

    row, reason = dp.find_confirmation(
        frame,
        available_at,
        "bullish",
        prepared=frame,
    )
    assert row is None
    assert reason == "no_m15_confirmation"

    # The first M15 candle closing strictly after the pivot confirmation may confirm.
    frame.loc[4, "stoch_k"] = 2.0
    row, reason = dp.find_confirmation(
        frame,
        available_at,
        "bullish",
        prepared=frame,
    )
    assert row is not None
    assert row.timestamp == timestamps[4]
    assert reason == "m15_stochastic_confirmation"


def test_m5_trigger_must_close_strictly_after_m15_confirmation() -> None:
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=12, freq="5min")
    frame = _ohlc(timestamps)
    available_at = timestamps[4]  # The M15 confirmation became available at 00:20.

    # A large breakout on the M5 bar that closes exactly at 00:20 must be ignored.
    frame.loc[3, "close"] = 110.0
    frame.loc[3, "high"] = 111.0

    # Build three post-confirmation bars, followed by the first valid breakout.
    frame.loc[4:6, "close"] = 100.0
    frame.loc[4:6, "high"] = 101.0
    frame.loc[7, "close"] = 102.0
    frame.loc[7, "high"] = 103.0

    row, reason = dp.find_execution_trigger(frame, available_at, "bullish", prepared=frame)

    assert row is not None
    assert row.timestamp == timestamps[7]
    assert reason == "m5_short_term_swing_break"


def test_confirmation_and_trigger_fail_closed_with_insufficient_post_stage_history() -> None:
    m15_ts = pd.date_range("2026-01-01T00:00:00Z", periods=4, freq="15min")
    m15 = _ohlc(m15_ts)
    m15["stoch_k"] = np.nan
    m15["stoch_d"] = np.nan
    m15_row, m15_reason = dp.find_confirmation(
        m15,
        m15_ts[0] + pd.Timedelta(minutes=15),
        "bullish",
        prepared=m15,
    )
    assert m15_row is None
    assert m15_reason == "no_m15_confirmation"

    m5_ts = pd.date_range("2026-01-01T00:00:00Z", periods=4, freq="5min")
    m5 = _ohlc(m5_ts)
    m5_row, m5_reason = dp.find_execution_trigger(
        m5,
        m5_ts[0] + pd.Timedelta(minutes=5),
        "bullish",
        prepared=m5,
    )
    assert m5_row is None
    assert m5_reason == "no_m5_david_paul_trigger"


def test_orchestrator_passes_stage_close_times_and_preserves_m5_open_label(monkeypatch) -> None:
    pivot_open = pd.Timestamp("2026-01-01T00:00:00Z")
    pivot_available = pd.Timestamp("2026-01-01T03:00:00Z")
    m15_ts = pd.date_range("2026-01-01T03:00:00Z", periods=8, freq="15min")
    m5_ts = pd.date_range("2026-01-01T04:00:00Z", periods=12, freq="5min")
    m15 = _ohlc(m15_ts)
    m5 = _ohlc(m5_ts)
    origins = pd.DataFrame(
        [
            {
                "timestamp": pivot_open,
                "pivot_confirmation_time": pivot_available,
                "direction": "bullish",
                "event": "david_paul_reverse_bullish",
                "reference": "H1:test",
                "setup_tf": "H1",
                "price_extreme": 95.0,
                "ma_value": 100.0,
            }
        ]
    )
    conf_open = m15_ts[2]
    trigger_open = m5_ts[6]
    observed = {}

    def fake_confirmation(_base, start_ts, _direction, **_kwargs):
        observed["pivot_available"] = pd.Timestamp(start_ts)
        return pd.Series({"timestamp": conf_open, "close": 101.0}), "test_confirmation"

    def fake_trigger(_base, start_ts, _direction, **_kwargs):
        observed["confirmation_available"] = pd.Timestamp(start_ts)
        return pd.Series({"timestamp": trigger_open, "close": 102.0}), "test_trigger"

    monkeypatch.setattr(orch_module, "find_confirmation", fake_confirmation)
    monkeypatch.setattr(orch_module, "find_execution_trigger", fake_trigger)

    diagnostics = []
    lifecycle, plans = StrategyOrchestratorV33().david_paul(
        m15,
        m5,
        precomputed_origins=origins,
        precomputed_m15=m15.assign(stoch_k=0.0, stoch_d=0.0),
        diagnostics=diagnostics,
    )

    expected_confirmation_available = conf_open + pd.Timedelta(minutes=15)
    expected_trigger_available = trigger_open + pd.Timedelta(minutes=5)
    assert observed["pivot_available"] == pivot_available
    assert observed["confirmation_available"] == expected_confirmation_available
    assert expected_confirmation_available > pivot_available
    assert expected_trigger_available > expected_confirmation_available
    assert len(plans) == 1

    lifecycle_summary = next(
        item for item in diagnostics
        if item.get("stage") == "lifecycle_summary"
    )
    orchestrator_summary = next(
        item for item in diagnostics
        if item.get("stage") == "orchestrator_summary"
    )
    assert lifecycle_summary["lifecycle_count"] == len(lifecycle)
    assert orchestrator_summary["origin_count"] == 1
    assert orchestrator_summary["plan_count"] == 1

    # Live Runner matches the plan to the M5 candle's open label.
    assert pd.Timestamp(plans[0].entry_time) == trigger_open

    confirmation_stage = next(row for row in lifecycle if row.stage == "confirmation")
    execution_stage = next(row for row in lifecycle if row.stage == "execution")
    assert pd.Timestamp(confirmation_stage.confirmation_time) == expected_confirmation_available
    assert pd.Timestamp(execution_stage.execution_time) == expected_trigger_available
    assert execution_stage.metadata["pivot_confirmation_time"] == pivot_available.isoformat()
    assert execution_stage.metadata["m15_confirmation_available_at"] == expected_confirmation_available.isoformat()
    assert execution_stage.metadata["m5_trigger_available_at"] == expected_trigger_available.isoformat()


@pytest.mark.parametrize(
    ("direction", "entry_price", "stop_price"),
    [
        ("bullish", 98.0, 99.0),
        ("bearish", 102.0, 101.0),
    ],
)
def test_orchestrator_rejects_dp_plan_with_stop_on_wrong_side(
    monkeypatch,
    direction: str,
    entry_price: float,
    stop_price: float,
) -> None:
    pivot_open = pd.Timestamp("2026-01-01T00:00:00Z")
    pivot_available = pd.Timestamp("2026-01-01T03:00:00Z")
    m15_ts = pd.date_range("2026-01-01T03:00:00Z", periods=8, freq="15min")
    m5_ts = pd.date_range("2026-01-01T04:00:00Z", periods=12, freq="5min")
    m15 = _ohlc(m15_ts)
    m5 = _ohlc(m5_ts)
    m15["high"] = 100.5
    m15["low"] = 99.5
    m5["high"] = 100.5
    m5["low"] = 99.5
    origins = pd.DataFrame(
        [
            {
                "timestamp": pivot_open,
                "pivot_confirmation_time": pivot_available,
                "direction": direction,
                "event": f"david_paul_reverse_{direction}",
                "reference": "H1:invalid-stop",
                "setup_tf": "H1",
                "price_extreme": stop_price,
                "ma_value": 100.0,
            }
        ]
    )
    conf_open = m15_ts[2]
    trigger_open = m5_ts[6]
    monkeypatch.setattr(
        orch_module,
        "find_confirmation",
        lambda *_args, **_kwargs: (
            pd.Series({"timestamp": conf_open, "close": 101.0}),
            "test_confirmation",
        ),
    )
    monkeypatch.setattr(
        orch_module,
        "find_execution_trigger",
        lambda *_args, **_kwargs: (
            pd.Series({"timestamp": trigger_open, "close": entry_price}),
            "test_trigger",
        ),
    )

    lifecycle, plans = StrategyOrchestratorV33().david_paul(
        m15,
        m5,
        precomputed_origins=origins,
        precomputed_m15=m15.assign(stoch_k=0.0, stoch_d=0.0),
    )

    assert plans == []
    invalidation = next(
        row for row in lifecycle if row.stage == "invalidated"
    )
    assert invalidation.status == "rejected"
    assert invalidation.reason == "divergence_pivot_not_valid_at_entry"
    assert invalidation.metadata["entry_price"] == entry_price
    assert invalidation.metadata["stop_price"] == stop_price


def test_orchestrator_invalidates_dp_setup_if_pivot_stop_is_breached_before_confirmation(
    monkeypatch,
) -> None:
    pivot_open = pd.Timestamp("2026-01-01T00:00:00Z")
    pivot_available = pd.Timestamp("2026-01-01T03:00:00Z")
    m15_ts = pd.date_range("2026-01-01T03:00:00Z", periods=8, freq="15min")
    m5_ts = pd.date_range("2026-01-01T04:00:00Z", periods=12, freq="5min")
    m15 = _ohlc(m15_ts)
    m5 = _ohlc(m5_ts)
    m15.loc[0, "high"] = 104.0
    origins = pd.DataFrame(
        [
            {
                "timestamp": pivot_open,
                "pivot_confirmation_time": pivot_available,
                "direction": "bearish",
                "event": "david_paul_reverse_bearish",
                "reference": "H1:breached-before-confirmation",
                "setup_tf": "H1",
                "price_extreme": 103.0,
                "ma_value": 100.0,
            }
        ]
    )
    monkeypatch.setattr(
        orch_module,
        "find_confirmation",
        lambda *_args, **_kwargs: (
            pd.Series({"timestamp": m15_ts[2], "close": 100.0}),
            "test_confirmation",
        ),
    )
    monkeypatch.setattr(
        orch_module,
        "find_execution_trigger",
        lambda *_args, **_kwargs: pytest.fail(
            "Execution trigger must not be evaluated after pivot stop breach"
        ),
    )

    lifecycle, plans = StrategyOrchestratorV33().david_paul(
        m15,
        m5,
        precomputed_origins=origins,
        precomputed_m15=m15.assign(stoch_k=0.0, stoch_d=0.0),
    )

    assert plans == []
    invalidation = next(row for row in lifecycle if row.stage == "invalidated")
    assert invalidation.reason == "divergence_pivot_breached_before_confirmation"
    assert invalidation.metadata["timeframe"] == "M15"
    assert invalidation.metadata["observed_extreme"] == 104.0


def test_orchestrator_invalidates_dp_setup_if_pivot_stop_is_breached_before_m5_entry(
    monkeypatch,
) -> None:
    pivot_open = pd.Timestamp("2026-01-01T00:00:00Z")
    pivot_available = pd.Timestamp("2026-01-01T03:00:00Z")
    m15_ts = pd.date_range("2026-01-01T03:00:00Z", periods=8, freq="15min")
    m5_ts = pd.date_range("2026-01-01T04:00:00Z", periods=12, freq="5min")
    m15 = _ohlc(m15_ts)
    m5 = _ohlc(m5_ts)
    m15["high"] = 100.5
    m15["low"] = 99.5
    m5["high"] = 100.5
    m5["low"] = 99.5
    m5.loc[4, "low"] = 98.0
    origins = pd.DataFrame(
        [
            {
                "timestamp": pivot_open,
                "pivot_confirmation_time": pivot_available,
                "direction": "bullish",
                "event": "david_paul_reverse_bullish",
                "reference": "H1:breached-before-entry",
                "setup_tf": "H1",
                "price_extreme": 99.0,
                "ma_value": 100.0,
            }
        ]
    )
    monkeypatch.setattr(
        orch_module,
        "find_confirmation",
        lambda *_args, **_kwargs: (
            pd.Series({"timestamp": m15_ts[2], "close": 100.0}),
            "test_confirmation",
        ),
    )
    monkeypatch.setattr(
        orch_module,
        "find_execution_trigger",
        lambda *_args, **_kwargs: (
            pd.Series({"timestamp": m5_ts[6], "close": 100.0}),
            "test_trigger",
        ),
    )

    lifecycle, plans = StrategyOrchestratorV33().david_paul(
        m15,
        m5,
        precomputed_origins=origins,
        precomputed_m15=m15.assign(stoch_k=0.0, stoch_d=0.0),
    )

    assert plans == []
    invalidation = next(row for row in lifecycle if row.stage == "invalidated")
    assert invalidation.reason == "divergence_pivot_breached_before_execution"
    assert invalidation.metadata["timeframe"] == "M5"
    assert invalidation.metadata["observed_extreme"] == 98.0


def test_dp_origin_fails_closed_without_ema89_warmup_history(monkeypatch) -> None:
    timestamps = pd.date_range("2026-01-01", periods=88, freq="1h", tz="UTC")
    close = pd.Series(np.linspace(100.0, 110.0, len(timestamps)))
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "is_complete": True,
        }
    )
    frame.loc[30, "low"] = frame.loc[30, "low"] - 5.0
    frame.loc[50, "low"] = frame.loc[50, "low"] - 2.0
    monkeypatch.setattr(dp, "_pivot_lows", lambda _x, left=2, right=2: [30, 50])
    monkeypatch.setattr(dp, "_pivot_highs", lambda _x, left=2, right=2: [])

    origins = dp.build_reverse_divergence_setups(frame, timeframe="H1")

    # Stochastic values can exist, but EMA89/its slope are not initialized
    # with fewer than 89 completed H1 bars, so no valid origin may pass.
    assert origins.empty


def test_orchestrator_waits_when_precomputed_origin_lacks_right_side_history() -> None:
    pivot_open = pd.Timestamp("2026-01-01T00:00:00Z")
    m15_ts = pd.date_range("2026-01-01T03:00:00Z", periods=8, freq="15min")
    m15 = _ohlc(m15_ts)
    m5 = _ohlc(pd.date_range("2026-01-01T04:00:00Z", periods=12, freq="5min"))
    h1 = _ohlc(pd.date_range("2026-01-01T00:00:00Z", periods=2, freq="1h"))
    origins = pd.DataFrame(
        [
            {
                "timestamp": pivot_open,
                "direction": "bullish",
                "event": "david_paul_reverse_bullish",
                "reference": "H1:test-missing-right-bars",
                "setup_tf": "H1",
                "price_extreme": 95.0,
                "ma_value": 100.0,
            }
        ]
    )

    lifecycle, plans = StrategyOrchestratorV33().david_paul(
        m15,
        m5,
        h1=h1,
        precomputed_origins=origins,
        precomputed_m15=m15.assign(stoch_k=0.0, stoch_d=0.0),
    )

    confirmation = next(row for row in lifecycle if row.stage == "confirmation")
    assert confirmation.status == "waiting"
    assert confirmation.reason == "insufficient_pivot_confirmation_history"
    assert plans == []
