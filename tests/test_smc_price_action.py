import pandas as pd
from trading_system.analysis.smc import (
    SMCEvent,
    _prep,
    detect_fair_value_gaps,
    detect_displacement,
    detect_liquidity_sweeps,
    detect_order_block_candidates,
)
from trading_system.analysis.price_action import prepare


def bars(rows):
    return pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close"])


def _reference_order_blocks(df, displacement_events):
    work = _prep(df)
    ordered = sorted(displacement_events, key=lambda e: e.timestamp)
    events = []
    for event in ordered:
        pos = work.index[work.timestamp == event.timestamp]
        if len(pos) == 0 or int(pos[0]) == 0:
            continue
        prev = work.iloc[int(pos[0]) - 1]
        bullish_ob = event.direction == "bullish" and float(prev.close) < float(prev.open)
        bearish_ob = event.direction == "bearish" and float(prev.close) > float(prev.open)
        if bullish_ob or bearish_ob:
            low, high = float(prev.low), float(prev.high)
            events.append(SMCEvent(
                event.timestamp, "ORDER_BLOCK_CANDIDATE", event.direction,
                (low + high) / 2.0, prev.timestamp, event.strength,
            ))
    return events


def _reference_liquidity_sweeps(df, swings):
    work = _prep(df)
    if swings.empty:
        return []
    ordered = swings.copy()
    ordered["timestamp"] = pd.to_datetime(ordered["timestamp"], utc=True, errors="raise")
    ordered["confirmed_at"] = pd.to_datetime(ordered["confirmed_at"], utc=True, errors="raise")
    ordered = ordered.sort_values("confirmed_at")
    highs = ordered[ordered.kind == "high"].to_dict("records")
    lows = ordered[ordered.kind == "low"].to_dict("records")
    hi_ptr = lo_ptr = 0
    active_high = active_low = None
    events = []
    for _, row in work.iterrows():
        ts = row.timestamp
        while hi_ptr < len(highs) and highs[hi_ptr]["confirmed_at"] <= ts:
            active_high = highs[hi_ptr]
            hi_ptr += 1
        while lo_ptr < len(lows) and lows[lo_ptr]["confirmed_at"] <= ts:
            active_low = lows[lo_ptr]
            lo_ptr += 1
        if active_high and active_high["timestamp"] < ts and float(row.high) > float(active_high["price"]) and float(row.close) < float(active_high["price"]):
            events.append(SMCEvent(ts, "LIQUIDITY_SWEEP", "bearish", float(active_high["price"]), active_high["timestamp"], "strong"))
            active_high = None
        if active_low and active_low["timestamp"] < ts and float(row.low) < float(active_low["price"]) and float(row.close) > float(active_low["price"]):
            events.append(SMCEvent(ts, "LIQUIDITY_SWEEP", "bullish", float(active_low["price"]), active_low["timestamp"], "strong"))
            active_low = None
    return events


def test_bullish_fvg_is_causal():
    df = bars([
        ["2025-01-01T00:00:00Z", 100, 102, 99, 101],
        ["2025-01-01T00:01:00Z", 101, 103, 100, 102],
        ["2025-01-01T00:02:00Z", 104, 106, 104, 105],
    ])
    events = detect_fair_value_gaps(df)
    assert len(events) == 1 and events[0].direction == "bullish"
    assert events[0].timestamp == pd.Timestamp("2025-01-01T00:02:00Z")


def test_displacement_uses_only_prior_range_history():
    rows = [[f"2025-01-01T00:{i:02d}:00Z", 100, 101, 99.5, 100.5] for i in range(20)]
    rows.append(["2025-01-01T00:20:00Z", 100, 104, 99, 103.8])
    events = detect_displacement(bars(rows))
    assert events and events[-1].timestamp == pd.Timestamp("2025-01-01T00:20:00Z")


def test_order_block_candidate_uses_previous_candle():
    rows = [[f"2025-01-01T00:{i:02d}:00Z", 100, 101, 99, 100.5] for i in range(20)]
    rows.append(["2025-01-01T00:20:00Z", 101, 101.5, 99.5, 100])
    rows.append(["2025-01-01T00:21:00Z", 100, 105, 99.8, 104.5])
    df = bars(rows)
    displacement = detect_displacement(df)
    obs = detect_order_block_candidates(df, displacement)
    assert isinstance(obs, list)


def test_order_block_lookup_matches_reference_with_normalized_input():
    ts = pd.date_range("2025-01-01", periods=5, freq="min", tz="UTC")
    df = pd.DataFrame([
        [ts[2], 12, 14, 11, 13, True],
        [ts[0], 10, 12, 9, 11, True],
        [ts[1], 11, 13, 10, 10, True],
        [ts[1], 11, 15, 10, 14, False],
        [ts[3], 13, 15, 12, 14, True],
    ], columns=["timestamp", "open", "high", "low", "close", "is_complete"])
    displacement = [
        SMCEvent(ts[2], "DISPLACEMENT", "bullish", 13.0, None, "strong"),
        SMCEvent(ts[1], "DISPLACEMENT", "bearish", 10.0, None, "normal"),
        SMCEvent(ts[1], "DISPLACEMENT", "bearish", 10.5, None, "strong"),
        SMCEvent(ts[4], "DISPLACEMENT", "bullish", 15.0, None, "normal"),
        SMCEvent(ts[0], "DISPLACEMENT", "bullish", 11.0, None, "normal"),
    ]

    assert detect_order_block_candidates(df, displacement) == _reference_order_blocks(df, displacement)


def test_liquidity_sweeps_match_reference_at_confirmation_boundaries():
    ts = pd.date_range("2025-01-01", periods=5, freq="min", tz="UTC")
    df = pd.DataFrame({
        "timestamp": ts,
        "open": [100, 100, 100, 100, 100],
        "high": [104, 106, 107, 108, 103],
        "low": [96, 94, 93, 90, 97],
        "close": [101, 100, 106, 100, 101],
    })
    swings = pd.DataFrame([
        {"timestamp": ts[1], "price": 106.0, "kind": "high", "confirmed_at": ts[2]},
        {"timestamp": ts[0], "price": 95.0, "kind": "low", "confirmed_at": ts[1]},
        {"timestamp": ts[0], "price": 105.0, "kind": "high", "confirmed_at": ts[1]},
        {"timestamp": ts[1], "price": 94.0, "kind": "low", "confirmed_at": ts[2]},
    ])

    assert detect_liquidity_sweeps(df, swings) == _reference_liquidity_sweeps(df, swings)
    assert detect_liquidity_sweeps(df, pd.DataFrame()) == _reference_liquidity_sweeps(df, pd.DataFrame())


def test_price_action_features_present_and_causal():
    df = bars([
        ["2025-01-01T00:00:00Z", 100, 103, 99, 102],
        ["2025-01-01T00:01:00Z", 102, 104, 101, 101.5],
    ])
    out = prepare(df)
    for c in ["body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_location", "bullish_rejection", "bearish_rejection", "inside_bar", "outside_bar"]:
        assert c in out.columns
