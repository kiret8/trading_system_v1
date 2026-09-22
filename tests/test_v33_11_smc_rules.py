import pandas as pd
from trading_system.strategy_v33.smc_rules import _time_in_killzone, _fvg_at, _premium_discount, _wick_sweep


def test_killzone_is_skopye_localized_and_dst_aware():
    assert _time_in_killzone(pd.Timestamp("2026-06-15 07:30:00+00:00")) is True
    assert _time_in_killzone(pd.Timestamp("2026-06-15 12:30:00+00:00")) is True
    assert _time_in_killzone(pd.Timestamp("2026-06-15 10:00:00+00:00")) is False


def test_bullish_fvg_geometry():
    x = pd.DataFrame([
        {"timestamp":"2026-01-01T10:00:00Z","open":100,"high":105,"low":99,"close":104},
        {"timestamp":"2026-01-01T10:15:00Z","open":104,"high":108,"low":103,"close":107},
        {"timestamp":"2026-01-01T10:30:00Z","open":107,"high":112,"low":106,"close":111},
    ])
    assert _fvg_at(x,2,"bullish") == (105.0,106.0)


def test_premium_discount():
    assert _premium_discount(90,100,80) == 0.5
    assert _premium_discount(85,100,80) < 0.5


def test_liquidity_sweep_requires_return_through_level():
    row = pd.Series({"open":99.8,"high":100.8,"low":99.7,"close":99.9})
    ok, extreme = _wick_sweep(row, 100.0, "bearish")
    assert ok is True
    assert extreme == 100.8


def test_bullish_sweep_is_below_ssl_and_closes_back_above():
    row = pd.Series({"open":100.1,"high":100.2,"low":99.0,"close":100.1})
    ok, extreme = _wick_sweep(row, 99.5, "bullish")
    assert ok is True
    assert extreme == 99.0
