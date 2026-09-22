import pandas as pd

from trading_system.strategies.entry import build_strategy_entries


def c(**extra):
    base = {
        "timestamp": "2026-01-01T10:00:00Z",
        "strategy_id": "trendline_break",
        "direction": "long",
        "candidate": True,
        "trigger_ready": True,
        "primary_evidence": "resistance_break",
    }
    base.update(extra)
    return pd.DataFrame([base])


def test_trendline_can_be_entry_ready_without_extra_strategy():
    out = build_strategy_entries(c())
    assert out.loc[0, "entry_state"] == "ENTRY_READY_REVIEW"


def test_smc_waits_for_trigger():
    out = build_strategy_entries(c(strategy_id="smc_continuation", trigger_ready=False, primary_evidence="displacement"))
    assert out.loc[0, "entry_state"] == "WAIT_CONFIRMATION"


def test_regular_divergence_requires_location_and_structure():
    out = build_strategy_entries(c(strategy_id="regular_divergence_reversal", primary_evidence="regular_bullish"), evaluation=pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-01-01T10:00:00Z"], utc=True),
        "location_confirmed": [False],
        "structure_confirmed": [True],
    }))
    assert out.loc[0, "entry_state"] == "WAIT_CONFIRMATION"


def test_regular_divergence_ready_with_both_confirmations():
    out = build_strategy_entries(c(strategy_id="regular_divergence_reversal", primary_evidence="regular_bullish"), evaluation=pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-01-01T10:00:00Z"], utc=True),
        "location_confirmed": [True],
        "structure_confirmed": [True],
    }))
    assert out.loc[0, "entry_state"] == "ENTRY_READY_REVIEW"
