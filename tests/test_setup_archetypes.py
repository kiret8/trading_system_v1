import pandas as pd

from trading_system.analysis.setup_archetypes import build_archetypes


def row(**extra):
    base = {
        "timestamp": pd.Timestamp("2026-01-01T10:00:00Z"),
        "is_complete": True,
        "confluence_score": 86.0,
        "mtf_context_state": "bullish",
        "htf_alignment": "bullish",
        "structure_direction": "bullish",
        "structure_bullish": True,
        "structure_bearish": False,
        "smc_latest_direction": "bullish",
        "nearest_zone_type": "demand",
        "location_near_zone": True,
        "retest_demand": True,
        "retest_supply": False,
        "price_action_bullish": True,
        "price_action_bearish": False,
        "div_event_kind": "none",
        "div_event_strength": 0.0,
        "div_event_confirmed": False,
    }
    base.update(extra)
    return pd.DataFrame([base])


def test_sd_retest_archetype():
    out = build_archetypes(row())
    assert out.loc[0, "setup_archetype"] == "sd_retest_continuation"
    assert bool(out.loc[0, "archetype_candidate"])


def test_pullback_is_not_true_mtf_conflict():
    out = build_archetypes(row(mtf_context_state="bearish", htf_alignment="bullish", structure_direction="bullish"))
    assert out.loc[0, "pullback_state"] == "bearish_pullback"
    assert not bool(out.loc[0, "true_mtf_conflict"])


def test_reversal_requires_divergence_and_location():
    out = build_archetypes(row(mtf_context_state="bearish", htf_alignment="bearish", structure_direction="bullish", smc_latest_direction="unknown", div_event_kind="regular_bullish", div_event_strength=80.0, div_event_confirmed=True))
    assert out.loc[0, "setup_archetype"] == "sweep_divergence_reversal"


def test_score_threshold_can_be_reached():
    out = build_archetypes(row(confluence_score=90.0))
    assert out.loc[0, "archetype_qualification"] == "QUALIFIED_REVIEW"
