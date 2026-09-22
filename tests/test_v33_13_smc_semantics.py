import numpy as np
import pandas as pd
from trading_system.strategy_v33.smc_diagnostics import compare_materialized_entry_models
from trading_system.strategy_v33.smc_rules import (
    BSL_KINDS,
    SSL_KINDS,
    _as_ns_ints,
    _entry_candidates,
    _htf_bias_aligned,
    _htf_context_state,
    _m5_mss_after_sweep_fast,
    _m5_limit_fill,
    _next_major_liquidity_fast,
    _prior_range_median,
    _setup_liquidity_kinds,
    _target_liquidity_kinds,
    _validate_targets,
    _nearest_structure_fast,
    _PivotCache,
)


def test_htf_alignment_is_independent_of_m15_location():
    assert _htf_bias_aligned("bullish", "bullish") is True
    assert _htf_bias_aligned("bullish", "bearish") is False
    assert _htf_bias_aligned("bullish", None) is False


def test_d1_primary_allows_h4_retracement_context():
    assert _htf_context_state("bullish", "bullish") == "aligned"
    assert _htf_context_state("bullish", "bearish") == "retracement"
    assert _htf_context_state("bearish", "bullish") == "retracement"
    assert _htf_context_state("bullish", None) == "neutral"


def test_setup_liquidity_side_matches_smc_chain():
    assert _setup_liquidity_kinds("bullish") == SSL_KINDS
    assert _setup_liquidity_kinds("bearish") == BSL_KINDS
    assert _target_liquidity_kinds("bullish") == BSL_KINDS
    assert _target_liquidity_kinds("bearish") == SSL_KINDS


def test_tp2_uses_opposite_liquidity_side():
    pools = pd.DataFrame({
        "available_at": pd.to_datetime([
            "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z",
            "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z",
        ]),
        "kind": ["PDL", "PDH", "M15_EQL", "M15_EQH"],
        "level": [95.0, 105.0, 97.0, 110.0],
        "source": ["test"] * 4,
    })
    ts_ns = _as_ns_ints(pd.to_datetime(["2026-01-01T01:00:00Z"]).array.asi8)[0]
    assert _next_major_liquidity_fast(pools, int(ts_ns), "bullish", 100.0) == 105.0
    assert _next_major_liquidity_fast(pools, int(ts_ns), "bearish", 100.0) == 97.0


def test_entry_models_are_deterministic_and_causal():
    fvg = (100.0, 104.0)
    order_block = (98.0, 102.0, 3)
    bullish = _entry_candidates(fvg, order_block, "bullish")
    bearish = _entry_candidates(fvg, order_block, "bearish")
    assert bullish == {"fvg_origin": 104.0, "fvg_ce": 102.0, "order_block": 100.0}
    assert bearish == {"fvg_origin": 100.0, "fvg_ce": 102.0, "order_block": 100.0}

    future_changed = _entry_candidates(fvg, order_block, "bullish")
    assert future_changed == bullish


def test_tp1_can_be_below_3r_when_tp3_is_at_least_3r():
    result = _validate_targets("bullish", 100.0, 1.0, 102.0, 103.0, 105.0)
    assert result == (2.0, 3.0, 5.0, None)
    result = _validate_targets("bullish", 100.0, 1.0, 101.5, 102.0, 103.0)
    assert result == (1.5, 2.0, 3.0, None)


def test_tp3_below_3r_is_not_an_execution_gate():
    result = _validate_targets("bullish", 100.0, 1.0, 102.0, 102.5, 102.9)
    assert result[-1] is None


def test_tp_order_is_directional_and_strict():
    assert _validate_targets("bullish", 100.0, 1.0, 101.0, 102.0, 103.0)[-1] is None
    assert _validate_targets("bullish", 100.0, 1.0, 101.0, 103.0, 102.0)[-1] == "tp3_le_tp2"
    assert _validate_targets("bearish", 100.0, 1.0, 99.0, 98.0, 97.0)[-1] is None
    assert _validate_targets("bearish", 100.0, 1.0, 99.0, 97.0, 98.0)[-1] == "tp3_ge_tp2"


def test_target_selection_does_not_use_future_pivots():
    timestamps = pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC")
    cache = _PivotCache([(timestamps[3], timestamps[2], 110.0)])
    decision_ns = int(_as_ns_ints(timestamps[:2].array.asi8)[-1])
    assert _nearest_structure_fast((cache,), decision_ns, "bullish", 100.0) is None


def test_entry_fill_starts_after_fvg_bar():
    m5 = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=2, freq="5min", tz="UTC"),
        "low": [99.0, 99.0], "high": [101.0, 101.0],
    })
    assert _m5_limit_fill(m5, m5.timestamp.iloc[0], 100.0, 2) == m5.timestamp.iloc[1]


def test_materialized_comparison_has_three_rows_per_candidate():
    timestamps = pd.date_range("2026-01-01", periods=3, freq="5min", tz="UTC")
    candidates = pd.DataFrame([
        {
            "candidate_index": index,
            "setup_timestamp": timestamps[0],
            "direction": "bullish",
            "fvg_timestamp": timestamps[0],
            "sweep_extreme": 99.0,
            "fvg_origin_entry": 100.0,
            "fvg_ce_entry": 101.0,
            "order_block_entry": 102.0,
            "tp1": 103.0,
            "tp2": 104.0,
            "tp3": 106.0,
        }
        for index in range(132)
    ])
    m5 = pd.DataFrame({"timestamp": timestamps, "open": [100.0] * 3, "close": [100.0] * 3, "low": [99.5, 100.5, 101.5], "high": [100.5, 101.5, 102.5]})
    comparison = compare_materialized_entry_models(candidates, m5)
    assert len(comparison) == 396
    assert comparison.groupby("candidate_index").size().eq(3).all()


def test_materialized_targets_are_identical_and_entries_only_change_geometry():
    timestamps = pd.date_range("2026-01-01", periods=3, freq="5min", tz="UTC")
    candidates = pd.DataFrame([{
        "candidate_index": 0, "setup_timestamp": timestamps[0], "direction": "bullish",
        "fvg_timestamp": timestamps[0], "sweep_extreme": 99.0,
        "fvg_origin_entry": 100.0, "fvg_ce_entry": 101.0, "order_block_entry": 102.0,
        "tp1": 103.0, "tp2": 104.0, "tp3": 106.0,
    }])
    m5 = pd.DataFrame({"timestamp": timestamps, "open": [100.0] * 3, "close": [100.0] * 3, "low": [99.5, 100.5, 101.5], "high": [100.5, 101.5, 102.5]})
    comparison = compare_materialized_entry_models(pd.concat([candidates] * 132, ignore_index=True).assign(candidate_index=range(132)), m5)
    one = comparison[comparison.candidate_index == 0].set_index("entry_model")
    assert one[["tp1", "tp2", "tp3", "sl"]].nunique().eq(1).all()
    assert one.entry.nunique() == 3
    assert one.tp3_r.nunique() == 3


def test_materialized_tp3_three_r_is_evaluated_per_entry():
    timestamps = pd.date_range("2026-01-01", periods=2, freq="5min", tz="UTC")
    candidates = pd.DataFrame([{
        "candidate_index": index, "setup_timestamp": timestamps[0], "direction": "bullish",
        "fvg_timestamp": timestamps[0], "sweep_extreme": 99.0,
        "fvg_origin_entry": 100.0, "fvg_ce_entry": 101.0, "order_block_entry": 102.0,
        "tp1": 103.0, "tp2": 104.0, "tp3": 106.0,
    } for index in range(132)])
    m5 = pd.DataFrame({"timestamp": timestamps, "open": [100.0] * 2, "close": [100.0] * 2, "low": [99.5, 100.5], "high": [100.5, 101.5]})
    comparison = compare_materialized_entry_models(candidates, m5)
    values = comparison[comparison.candidate_index == 0].set_index("entry_model")
    assert bool(values.loc["fvg_origin", "tp3_ge_3r"])
    assert not bool(values.loc["fvg_ce", "tp3_ge_3r"])
    assert not bool(values.loc["order_block", "tp3_ge_3r"])


def test_target_behind_entry_is_marked_invalid_not_reselected():
    """A fixed TP1 that sits behind a deeper entry must be flagged invalid, never swapped for TP2/TP3."""
    timestamps = pd.date_range("2026-01-01", periods=2, freq="5min", tz="UTC")
    candidates = pd.DataFrame([{
        "candidate_index": index, "setup_timestamp": timestamps[0], "direction": "bullish",
        "fvg_timestamp": timestamps[0], "sweep_extreme": 99.0,
        # order_block entry (103.0) sits beyond the fixed TP1 (101.5), so TP1 is behind that entry.
        "fvg_origin_entry": 100.0, "fvg_ce_entry": 101.0, "order_block_entry": 103.0,
        "tp1": 101.5, "tp2": 104.0, "tp3": 110.0,
    } for index in range(132)])
    m5 = pd.DataFrame({"timestamp": timestamps, "open": [100.0] * 2, "close": [100.0] * 2, "low": [99.5, 100.5], "high": [100.5, 101.5]})
    comparison = compare_materialized_entry_models(candidates, m5)
    row = comparison[(comparison.candidate_index == 0) & (comparison.entry_model == "order_block")].iloc[0]
    assert row.tp1 == 101.5  # target identity unchanged
    assert bool(row.tp1_behind_entry)
    assert not bool(row.tp1_valid)
    assert row.tp1_r < 0

    origin_row = comparison[(comparison.candidate_index == 0) & (comparison.entry_model == "fvg_origin")].iloc[0]
    assert origin_row.tp1 == 101.5  # same target price as order_block row
    assert bool(origin_row.tp1_valid)
    assert origin_row.tp1_r > 0


def test_timestamp_resolutions_normalize_to_nanoseconds():
    timestamps = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
    timestamps = timestamps.tz_localize(None)
    ns = _as_ns_ints(timestamps.astype("datetime64[ns]").array.asi8)
    us = _as_ns_ints(timestamps.astype("datetime64[us]").array.asi8)
    ms = _as_ns_ints(timestamps.astype("datetime64[ms]").array.asi8)
    assert np.array_equal(ns, us)
    assert np.array_equal(ns, ms)


def test_displacement_baseline_excludes_current_bar():
    ranges = np.ones(22, dtype=float)
    ranges[20] = 100.0
    baseline = _prior_range_median(ranges)
    assert np.isnan(baseline[19])
    assert baseline[20] == 1.0
    assert baseline[21] == 1.0


def test_mss_rejects_pivot_not_available_at_candidate_bar():
    timestamps = pd.date_range("2026-01-01 10:00:00Z", periods=8, freq="5min")
    cache = _PivotCache([(timestamps[7], timestamps[6], 101.0)])
    closes = np.full(len(timestamps), 100.0)
    closes[6] = 102.0
    assert _m5_mss_after_sweep_fast(
        timestamps.array.asi8, closes, 4, "bullish", cache, max_bars=2
    ) == (None, None)
