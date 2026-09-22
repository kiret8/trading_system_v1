import pandas as pd

from trading_system.events.setup_instances import build_setup_instances
from trading_system.events.trade_events import build_trade_events


def test_consecutive_rows_become_one_instance():
    c = pd.DataFrame([
        {"timestamp":"2026-01-01T10:00:00Z","strategy_id":"trendline_break","direction":"long","evidence_strength":70,"primary_evidence":"break","entry_state":"ENTRY_READY_REVIEW"},
        {"timestamp":"2026-01-01T10:05:00Z","strategy_id":"trendline_break","direction":"long","evidence_strength":75,"primary_evidence":"retest","entry_state":"ENTRY_READY_REVIEW"},
        {"timestamp":"2026-01-01T10:10:00Z","strategy_id":"trendline_break","direction":"long","evidence_strength":72,"primary_evidence":"retest","entry_state":"WAIT_CONFIRMATION"},
    ])
    out = build_setup_instances(c, timeframe="M5")
    assert len(out) == 1
    assert out.loc[0, "candidate_rows"] == 3
    assert out.loc[0, "entry_ready_review_rows"] == 2


def test_large_gap_starts_new_instance():
    c = pd.DataFrame([
        {"timestamp":"2026-01-01T10:00:00Z","strategy_id":"price_action","direction":"long","evidence_strength":60},
        {"timestamp":"2026-01-01T10:05:00Z","strategy_id":"price_action","direction":"long","evidence_strength":65},
        {"timestamp":"2026-01-01T10:20:00Z","strategy_id":"price_action","direction":"long","evidence_strength":70},
    ])
    out = build_setup_instances(c, timeframe="M5")
    assert len(out) == 2


def test_opposite_directions_are_separate_instances():
    c = pd.DataFrame([
        {"timestamp":"2026-01-01T10:00:00Z","strategy_id":"smc_continuation","direction":"long","evidence_strength":70},
        {"timestamp":"2026-01-01T10:00:00Z","strategy_id":"smc_continuation","direction":"short","evidence_strength":70},
    ])
    out = build_setup_instances(c, timeframe="M5")
    assert len(out) == 2


def test_trade_event_is_one_per_instance():
    instances = pd.DataFrame([{
        "setup_instance_id":"abc", "strategy_id":"smc_continuation", "direction":"long",
        "timeframe":"M5", "trigger_timestamp":"2026-01-01T10:00:00Z"
    }])
    events = build_trade_events(instances)
    assert len(events) == 1
    assert events.loc[0, "event_type"] == "SETUP_TRIGGER"
