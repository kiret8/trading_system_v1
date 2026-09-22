import pandas as pd

from trading_system.analysis.entry_model import build_entry_frame


def base(**extra):
    row = {
        "timestamp": pd.Timestamp("2026-01-01T10:00:00Z"),
        "setup_qualification": "QUALIFIED_REVIEW",
        "setup_type": "continuation_candidate",
        "setup_direction": "long",
        "nearest_zone_type": "demand",
        "retest_demand": True,
        "price_action_bullish": True,
        "price_action_bearish": False,
        "engulfing_bullish": False,
        "engulfing_bearish": False,
        "bullish_rejection": True,
        "bearish_rejection": False,
        "structure_bullish": True,
        "structure_bearish": False,
        "divergence_bullish": False,
        "divergence_bearish": False,
        "flow_status": "PROXY",
        "flow_verified": False,
        "proxy_delta": 10.0,
        "close": 3300.0,
    }
    row.update(extra)
    return pd.DataFrame([row])


def test_long_continuation_is_ready():
    out = build_entry_frame(base())
    assert out.loc[0, "entry_readiness"] == "READY_FOR_RISK_REVIEW_LONG"
    assert out.loc[0, "entry_flow_aligned"] == "aligned"


def test_opposed_proxy_flow_does_not_block_but_marks_opposed():
    out = build_entry_frame(base(proxy_delta=-10.0))
    assert out.loc[0, "entry_readiness"] == "READY_FOR_RISK_REVIEW_LONG"
    assert out.loc[0, "entry_flow_aligned"] == "opposed"


def test_no_retest_not_ready():
    out = build_entry_frame(base(retest_demand=False))
    assert out.loc[0, "entry_readiness"] == "NOT_READY"


def test_reversal_requires_divergence():
    out = build_entry_frame(
        base(
            setup_type="reversal_candidate",
            divergence_bullish=False,
        )
    )
    assert out.loc[0, "entry_readiness"] == "NOT_READY"


def test_reversal_with_divergence_can_be_ready():
    out = build_entry_frame(
        base(
            setup_type="reversal_candidate",
            divergence_bullish=True,
        )
    )
    assert out.loc[0, "entry_readiness"] == "READY_FOR_RISK_REVIEW_LONG"


def test_short_continuation_is_ready():
    out = build_entry_frame(
        base(
            setup_direction="short",
            setup_type="continuation_candidate",
            nearest_zone_type="supply",
            retest_demand=False,
            retest_supply=True,
            price_action_bullish=False,
            price_action_bearish=True,
            bullish_rejection=False,
            bearish_rejection=True,
            structure_bullish=False,
            structure_bearish=True,
            proxy_delta=-10.0,
        )
    )
    assert out.loc[0, "entry_readiness"] == "READY_FOR_RISK_REVIEW_SHORT"
