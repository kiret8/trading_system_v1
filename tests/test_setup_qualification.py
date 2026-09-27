import pandas as pd

from trading_system.analysis.setup_qualification import qualify_frame


def base(**extra):
    row = {
        "timestamp": pd.Timestamp("2026-01-01T10:00:00Z"),
        "is_complete": True,
        "hard_block": False,
        "confluence_score": 80.0,
        "mtf_context_state": "bullish",
        "direction_bias": "bullish",
        "structure_direction": "bullish",
        "structure_bullish": True,
        "nearest_zone_type": "demand",
        "location_near_zone": True,
        "price_action_bullish": True,
        "price_action_bearish": False,
        "smc_latest_direction": "bullish",
        "divergence_bullish": False,
        "divergence_bearish": False,
        "macro_conflict": False,
        "mtf_conflict": False,
        "news_lock": False,
    }
    row.update(extra)
    return pd.DataFrame([row])


def test_continuation_qualifies():
    out = qualify_frame(base())
    assert out.loc[0, "setup_direction"] == "long"
    assert out.loc[0, "setup_type"] == "continuation_candidate"
    assert out.loc[0, "setup_qualification"] == "QUALIFIED_REVIEW"


def test_divergence_alone_does_not_qualify():
    df = base(
        mtf_context_state="bearish",
        direction_bias="bearish",
        structure_direction="bullish",
        price_action_bullish=False,
        smc_latest_direction="unknown",
        divergence_bullish=True,
        nearest_zone_type="none",
        location_near_zone=False,
    )
    out = qualify_frame(df)
    assert not bool(out.loc[0, "reverse_long_candidate"])
    assert out.loc[0, "setup_qualification"] == "NOT_QUALIFIED"


def test_reverse_requires_location_and_structure():
    df = base(
        mtf_context_state="bearish",
        direction_bias="bearish",
        price_action_bullish=False,
        smc_latest_direction="unknown",
        nearest_zone_type="demand",
        divergence_bullish=True,
    )
    out = qualify_frame(df)
    assert bool(out.loc[0, "reverse_long_candidate"])
    assert out.loc[0, "setup_type"] == "reversal_candidate"


def test_conflict_does_not_block_high_score():
    out = qualify_frame(base(macro_conflict=True, confluence_score=99.0))
    assert not bool(out.loc[0, "setup_blocked"])
    assert out.loc[0, "setup_qualification"] == "QUALIFIED_REVIEW"
