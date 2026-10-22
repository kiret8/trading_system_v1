from scripts.dp_tfb_two_year_25k_1pct_experiment import (
    AGGREGATE_OPEN_RISK_CAP as BASELINE_OPEN_RISK_CAP,
    build_execution_config as build_uncapped_execution_config,
)
from scripts.dp_tfb_two_year_25k_1pct_open_risk_cap4_experiment import (
    AGGREGATE_OPEN_RISK_CAP,
    BREAKOUT_MAX_POSITIONS,
    END,
    INITIAL_CAPITAL,
    MID,
    RISK_FRACTION,
    START,
    build_execution_config,
)


def test_four_percent_open_risk_cap_changes_only_the_aggregate_cap():
    baseline = build_uncapped_execution_config()
    capped = build_execution_config()

    assert BASELINE_OPEN_RISK_CAP is None
    assert baseline.max_total_open_risk is None

    assert AGGREGATE_OPEN_RISK_CAP == 0.04
    assert capped.initial_capital == INITIAL_CAPITAL == 25_000.0
    assert capped.risk_fraction == RISK_FRACTION == 0.01
    assert capped.risk_tiers == (0.01,)
    assert capped.max_total_open_risk == 0.04
    assert capped.breakout_max_positions is None
    assert BREAKOUT_MAX_POSITIONS is None


def test_four_percent_cap_runner_keeps_the_original_two_year_period():
    assert START.isoformat() == "2024-09-10T00:00:00+00:00"
    assert MID.isoformat() == "2025-09-10T00:00:00+00:00"
    assert END.isoformat() == "2026-09-10T00:00:00+00:00"
