import pandas as pd
import pytest
from trading_system.backtesting.engine import BacktestConfig, backtest_trade_plans, summarize_backtest


def _bars():
    return pd.DataFrame({
        'timestamp': pd.to_datetime([f'2025-01-01T00:{m:02d}:00Z' for m in range(0, 30, 5)]),
        'open':[100,101,102,103,104,105],
        'high':[101,102,104,106,107,108],
        'low':[99,100,101,102,103,104],
        'close':[100,101,103,105,106,107],
        'spread':[2,2,2,2,2,2],
    })


def _plans():
    return pd.DataFrame({
        'trade_event_id':['e1','e2'], 'setup_instance_id':['s1','s2'],
        'strategy_id':['price_action','trendline_break'], 'direction':['long','short'],
        'timeframe':['M5','M5'],
        'event_timestamp':pd.to_datetime(['2025-01-01T00:00:00Z','2025-01-01T00:05:00Z']),
        'entry_price':[100.,101.], 'stop_price':[99.,104.], 'target_price':[102.,95.],
        'target_r':[2.,2.], 'risk_fraction':[0.01,0.01],
    })


def test_long_target_first():
    out=backtest_trade_plans(_bars(), _plans().iloc[[0]], BacktestConfig(point=0.01))
    assert out.iloc[0].result == 'WIN'
    assert out.iloc[0].raw_r == pytest.approx(2.0)
    assert out.iloc[0].net_r < 2.0


def test_short_stop_first():
    out=backtest_trade_plans(_bars(), _plans().iloc[[1]], BacktestConfig(point=0.01))
    assert out.iloc[0].result == 'LOSS'
    assert out.iloc[0].raw_r == pytest.approx(-1.0)


def test_same_bar_policy_ambiguous():
    bars=_bars().copy(); bars.loc[1,'high']=102; bars.loc[1,'low']=98
    plan=_plans().iloc[[0]]
    out=backtest_trade_plans(bars, plan, BacktestConfig(point=0.01, same_bar_policy='ambiguous'))
    assert out.iloc[0].result == 'AMBIGUOUS'


def test_summary_has_strategy_metrics():
    out=backtest_trade_plans(_bars(), _plans(), BacktestConfig(point=0.01))
    s=summarize_backtest(out)
    assert set(['strategy_id','trades','win_rate','expectancy_r','profit_factor','max_drawdown_r']).issubset(s.columns)


def test_multi_target_tp1_partial_and_break_even():
    bars = pd.DataFrame({
        'timestamp': pd.to_datetime([f'2025-01-01T00:{m:02d}:00Z' for m in range(0, 30, 5)]),
        'open':[100,100,101,102,100.5,100.0],
        'high':[100.5,101.2,102.2,103.2,101.5,100.8],
        'low':[99.5,99.8,100.2,101.5,100.0,99.9],
        'close':[100,101,102,102.5,100.8,100.2],
        'spread':[2,2,2,2,2,2],
    })
    plans = pd.DataFrame({
        'trade_event_id':['e1'], 'setup_instance_id':['s1'], 'strategy_id':['smc'], 'direction':['long'],
        'timeframe':['M5'], 'event_timestamp':pd.to_datetime(['2025-01-01T00:00:00Z']),
        'entry_price':[100.0], 'stop_price':[99.0], 'target_price':[101.0], 'target_r':[1.0], 'risk_fraction':[0.01],
        'target1_price':[101.0], 'target2_price':[102.0], 'target3_price':[103.0],
        'target1_r':[1.0], 'target2_r':[2.0], 'target3_r':[3.0],
        'target1_fraction':[0.60], 'target2_fraction':[0.25], 'target3_fraction':[0.15],
        'move_stop_to_break_even_at_target1':[True],
    })
    out = backtest_trade_plans(bars, plans, BacktestConfig(point=0.01))
    row = out.iloc[0]
    assert bool(row.tp1_hit) is True
    assert bool(row.tp2_hit) is True
    assert bool(row.tp3_hit) is True
    assert bool(row.stop_moved_to_be) is True
    assert row.raw_r == pytest.approx(1.55)


def test_v33_adapter_maps_trade_plan_schema():
    from trading_system.backtesting.v33 import adapt_v33_trade_plans

    plans = pd.DataFrame({
        "setup_id": ["s1"],
        "strategy": ["smc"],
        "direction": ["bullish"],
        "entry_time": pd.to_datetime(["2025-01-01T00:00:00Z"]),
        "entry_price": [100.0],
        "stop_price": [99.0],
        "target_price": [102.0],
        "reward_r": [2.0],
        "metadata": [{"risk_fraction": 0.01}],
        "target1_price": [101.0],
        "target2_price": [102.0],
        "target3_price": [None],
        "target1_r": [1.0],
        "target2_r": [2.0],
        "target3_r": [None],
        "target1_fraction": [0.60],
        "target2_fraction": [0.25],
        "target3_fraction": [None],
    })
    out = adapt_v33_trade_plans(plans)

    assert out.iloc[0].trade_event_id == "s1"
    assert out.iloc[0].direction == "long"
    assert out.iloc[0].timeframe == "M5"
    assert out.iloc[0].risk_fraction == pytest.approx(0.01)


def test_news_force_close_uses_first_future_cutoff():
    from trading_system.backtesting.engine import BacktestConfig, backtest_trade_plans

    bars = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2025-01-01T00:00:00Z",
            "2025-01-01T00:05:00Z",
            "2025-01-01T00:10:00Z",
            "2025-01-01T00:15:00Z",
        ]),
        "open": [100, 100, 100, 100],
        "high": [100.5, 100.5, 100.5, 100.5],
        "low": [99.5, 99.5, 99.5, 99.5],
        "close": [100.0, 100.2, 100.4, 100.6],
    })
    plans = pd.DataFrame({
        "trade_event_id": ["e1"], "setup_instance_id": ["s1"],
        "strategy_id": ["smc"], "direction": ["long"], "timeframe": ["M5"],
        "event_timestamp": pd.to_datetime(["2025-01-01T00:00:00Z"]),
        "entry_price": [100.0], "stop_price": [99.0], "target_price": [105.0],
        "target_r": [5.0], "risk_fraction": [0.01],
    })
    news = pd.DataFrame({
        "published_at": pd.to_datetime(["2025-01-01T00:10:00Z"]),
        "event_at": pd.to_datetime(["2025-01-01T00:10:00Z"]),
        "impact": ["high"], "currency": ["USD"], "scheduled": [True], "importance_stars": [3],
    })
    out = backtest_trade_plans(bars, plans, BacktestConfig(news_events=news))
    assert out.iloc[0].resolution == "high_impact_news_force_close_scheduled"
    assert out.iloc[0].exit_price == pytest.approx(100.0)


def test_news_force_close_uses_m1_precision_bar_when_available():
    from trading_system.backtesting.engine import BacktestConfig, backtest_trade_plans

    bars = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2025-01-01T00:00:00Z",
            "2025-01-01T00:05:00Z",
            "2025-01-01T00:10:00Z",
            "2025-01-01T00:15:00Z",
        ]),
        "open": [100, 100, 100, 100],
        "high": [100.5, 100.5, 100.5, 100.5],
        "low": [99.5, 99.5, 99.5, 99.5],
        "close": [100.0, 100.2, 100.4, 100.6],
    })
    m1 = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2025-01-01T00:06:00Z",
            "2025-01-01T00:07:00Z",
            "2025-01-01T00:08:00Z",
        ]),
        "open": [100.1, 100.2, 100.3],
        "high": [100.2, 100.3, 100.4],
        "low": [100.0, 100.1, 100.2],
        "close": [100.2, 100.3, 100.4],
        "spread": [2, 2, 2],
    })
    plans = pd.DataFrame({
        "trade_event_id": ["e1"], "setup_instance_id": ["s1"],
        "strategy_id": ["smc"], "direction": ["long"], "timeframe": ["M5"],
        "event_timestamp": pd.to_datetime(["2025-01-01T00:00:00Z"]),
        "entry_price": [100.0], "stop_price": [99.0], "target_price": [105.0],
        "target_r": [5.0], "risk_fraction": [0.01],
    })
    news = pd.DataFrame({
        "published_at": pd.to_datetime(["2025-01-01T00:10:00Z"]),
        "event_at": pd.to_datetime(["2025-01-01T00:10:00Z"]),
        "impact": ["high"], "currency": ["USD"], "scheduled": [True], "importance_stars": [3],
    })
    out = backtest_trade_plans(
        bars,
        plans,
        BacktestConfig(news_events=news, news_bars=m1),
    )
    assert out.iloc[0].resolution == "high_impact_news_force_close_scheduled"
    assert out.iloc[0].exit_price == pytest.approx(100.2)
    assert out.iloc[0].exit_timestamp == pd.Timestamp("2025-01-01T00:07:00Z")
