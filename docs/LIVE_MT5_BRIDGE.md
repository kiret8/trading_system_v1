# Python V33 -> MT5 Live Bridge

## Purpose

The live architecture is:

Python V33 strategy engine
-> MT5 Python API
-> MetaTrader 5 terminal
-> broker.

The bridge is execution infrastructure. It does not port the strategies to MQL5.

## Strategy scope

The live runner calls only:

- price_action
- david_paul_reverse_divergence
- TrendFollowingBreakoutStrategy

The research method StrategyOrchestratorV33.run() is intentionally not used by the live runner because it also generates SMC, supply/demand, and regular-divergence branches. The legacy `trendline_break` tactic is not enabled in the live runner.

SMC is used only as an existing event/confirmation layer where the current Trendline Break method already consumes SMC events. No generate_smc_setups() call is made and no SMC TradePlan is created.

## Data path

MT5MarketData pulls completed D1/H4/H1/M15/M5 bars from the MT5 Python API. The breakout strategy also processes completed M1 bars for its trailing-stop updates.

The bridge then reuses the repository analysis modules for:

- exact Price Action feature preparation
- causal market-structure events
- SMC event detection only
- causal multi-touch trendlines with the existing three-touch rule
- causal H1 supply/demand zone construction and annotation

The TrendFollowingBreakoutStrategy uses the reviewed D1 EMA-200 regime, H4 20-bar breakout and Wilder ATR calculations from `strategy_v33/trend_following_breakout.py`. It fetches at least 260 D1 bars for the EMA warm-up without changing the D1 history window used by Price Action and David Paul. Its M1 trailing stop uses the highest/lowest completed M1 extreme and the latest causally available H4 ATR.

## Risk

The live default is 0.01 (1%) risk per trade, sized from current account equity. The per-trade hard maximum is 1%. There is no aggregate open-risk cap or bot-side concurrent-position count limit by default, as explicitly configured for this deployment.

Volume is calculated from actual MT5 account equity and the symbol-specific loss at the planned stop using order_calc_profit(), then rounded down to the broker volume_step. With no aggregate cap, overlapping 1% positions can create substantial combined exposure; broker margin, volume, and execution limits still apply.

## Execution

For real execution:

1. Build a TradePlanV33 from the existing Python strategy method.
2. Re-check the repository session/news gate.
3. Calculate broker-aware volume.
4. Build an MT5 market request with current bid/ask.
5. Run order_check().
6. Only after a successful pre-check, call order_send().
7. Track the resulting order/deal ticket and reconcile the resulting position.

The CLI defaults to dry-run and must be given --live for actual order submission.

## Session and news

The entry gate reuses setup_reading_allowed(), which implements the Europe/Skopje weekday session and the configured scheduled USD high-impact T-15/T+15 lock.

Open positions are handled separately from setup reading:

- every bot-managed position is closed at the Friday/weekend boundary
- from 22:45 to 00:15 Europe/Skopje, SL is removed
- at/after 00:15, the saved SL is restored
- a position opened within 15 minutes before scheduled USD high-impact news is forced closed at T-3

Unscheduled breaking news remains descriptive fundamental context only.

The normalized news_events.parquet file must be fresh enough for new entries. A stale, missing, or structurally invalid file causes the bridge to skip new strategy evaluation rather than bypass the news guard. The existing GDELT daily-context file is also loaded into the same fundamental snapshot as descriptive global context.

Strategy parameters are fixed for each run; the live bridge does not learn, optimize, or change tactics from recent wins/losses. Test alternatives offline against saved data with separate validation periods, then select and deploy a reviewed configuration manually. Keep the live rule set frozen during a run.

## Restart safety

State is persisted atomically in data/live_mt5/state.json.

The bridge stores:

- last processed completed M5 bar
- last processed completed M1 bar and TFB H4 signal close
- executed setup IDs
- managed ticket/setup relationships
- original stop for rollover restoration
- last observed SL/TP

At startup, an empty state file is seeded with the latest completed M1, M5, and H4 timestamps so old signals are not immediately traded after a fresh install or lost state.

Tracked positions are reconciled after restart, and externally changed SL/TP/volume values are audited rather than silently overwritten.

## First controlled validation

Run the strategy and live-bridge unit tests first:

    pytest -q tests/test_live_mt5.py tests/test_trend_following_breakout.py

Then validate the actual terminal link in dry-run mode for one cycle:

    python -m trading_system.live_mt5.cli --once

The first startup intentionally seeds the latest completed M5 timestamp and does not trade an already-existing signal. After the next completed M5 bar, run the dry-run cycle again (or run without --once) and inspect data/live_mt5/audit.jsonl. A signal-producing cycle should reach market-data acquisition, strategy-cycle evaluation, risk decisions for any generated plan, and a DRY_RUN order request.

Only after those checks should a demo-account execution test be made with:

    python -m trading_system.live_mt5.cli --once --live

Use a demo account and a controlled market window. The live test is intentionally one cycle; it is not a multi-hour backtest.
