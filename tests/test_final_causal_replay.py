from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

from trading_system.fundamental.replay import prepare_daily_context, snapshot_at


def _load_final_replay():
    path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "simulate_final_causal_portfolio_backtest.py"
    )
    spec = importlib.util.spec_from_file_location("final_causal_replay_test", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load final replay module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_daily_context_is_not_available_during_its_own_utc_day() -> None:
    context = pd.DataFrame(
        [
            {
                "day": "2026-10-01",
                "gold_bias": "bullish",
                "usd_bias": "bearish",
                "gold_relevance": 0.8,
                "usd_relevance": 0.6,
                "confidence": 0.9,
                "raw_rows": 100,
                "candidate_rows": 10,
            }
        ]
    )
    prepared = prepare_daily_context(context)

    same_day = snapshot_at(
        pd.DataFrame(),
        pd.Timestamp("2026-10-01 18:00:00+00:00"),
        daily_context=prepared,
    )
    next_day = snapshot_at(
        pd.DataFrame(),
        pd.Timestamp("2026-10-02 00:00:00+00:00"),
        daily_context=prepared,
    )

    assert same_day.available is False
    assert next_day.available is True
    assert next_day.gold_bias == "bullish"


def test_final_replay_keeps_signal_and_live_execution_timestamps_separate() -> None:
    module = _load_final_replay()
    plans = [
        type(
            "Plan",
            (),
            {
                "__dict__": {
                    "setup_id": "causal-test",
                    "strategy": "price_action",
                    "direction": "bullish",
                    "entry_time": pd.Timestamp("2026-10-02 12:30:00+00:00"),
                    "entry_price": 2000.0,
                    "stop_price": 1990.0,
                    "target_price": 2020.0,
                    "reward_r": 2.0,
                }
            },
        )()
    ]
    news = pd.DataFrame(
        [
            {
                "published_at": "2026-10-01T00:00:00Z",
                "event_at": pd.NaT,
                "currency": None,
                "impact": "low",
                "scheduled": False,
                "gold_bias": "neutral",
                "usd_bias": "neutral",
                "gold_relevance": 0.0,
                "usd_relevance": 0.0,
                "confidence": 0.5,
                "event_id": "ctx",
            }
        ]
    )
    out = module._attach_execution_and_fundamental_context(
        plans,
        signal_time=pd.Timestamp("2026-10-02 12:30:00+00:00"),
        execution_time=pd.Timestamp("2026-10-02 12:35:00+00:00"),
        news=news,
        daily_context=pd.DataFrame(),
        execution_mark_price=2001.0,
    )

    assert len(out) == 1
    assert out[0]["signal_time"] == pd.Timestamp("2026-10-02 12:30:00+00:00")
    assert out[0]["live_execution_time"] == pd.Timestamp("2026-10-02 12:35:00+00:00")
    assert out[0]["entry_time"] == pd.Timestamp("2026-10-02 12:35:00+00:00")
    assert out[0]["execution_mark_price_m1_open"] == 2001.0


def test_final_replay_uses_live_window_counts() -> None:
    assert _load_final_replay().LIVE_COUNTS == {
        "D1": 120,
        "H4": 300,
        "H1": 750,
        "M15": 1500,
        "M5": 3000,
    }
