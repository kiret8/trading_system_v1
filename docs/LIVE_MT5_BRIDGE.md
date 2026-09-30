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
- trendline_break
- david_paul_reverse_divergence

The research method StrategyOrchestratorV33.run() is intentionally not used by the live runner because it also generates SMC, supply/demand, and regular-divergence branches.

SMC is used only as an existing event/confirmation layer where the current Trendline Break method already consumes SMC events. No generate_smc_setups() call is made and no SMC TradePlan is created.

## Data path

MT5MarketData pulls completed D1/H4/H1/M15/M5 bars from the MT5 Python API.

The bridge then reuses the repository analysis modules for:

- exact Price Action feature preparation
- causal market-structure events
- SMC event detection only
- causal multi-touch trendlines with the existing three-touch rule
- causal H1 supply/demand zone construction and annotation

No strategy formulas are duplicated in the bridge.

## Risk

The live default is 0.005 risk fraction (0.5%) per trade. The hard maximum remains 0.01 (1%).

Volume is calculated from the actual MT5 account equity and the symbol-specific loss at the planned stop using order_calc_profit(), then rounded down to the broker volume_step. Existing open-position stop risk is checked before a new order; the default total-open-risk cap is 0.04.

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

- from 22:45 to 00:15 Europe/Skopje, SL is removed
- at/after 00:15, the saved SL is restored
- a position opened within 15 minutes before scheduled USD high-impact news is forced closed at T-3

Unscheduled breaking news remains descriptive fundamental context only.

The normalized news_events.parquet file must be fresh enough for new entries. A stale, missing, or structurally invalid file causes the bridge to skip new strategy evaluation rather than bypass the news guard. The existing GDELT daily-context file is also loaded into the same fundamental snapshot as descriptive global context.

## Restart safety

State is persisted atomically in data/live_mt5/state.json.

The bridge stores:

- last processed completed M5 bar
- executed setup IDs
- managed ticket/setup relationships
- original stop for rollover restoration
- last observed SL/TP

At startup, an empty state file is seeded with the latest completed M5 timestamp so an old signal is never immediately traded after a fresh install or lost state.

Tracked positions are reconciled after restart, and externally changed SL/TP/volume values are audited rather than silently overwritten.

## First controlled validation

Run the unit tests first:

    pytest -q tests/test_live_mt5.py

Then validate the actual terminal link in dry-run mode for one cycle:

    python -m trading_system.live_mt5.cli --once

The first startup intentionally seeds the latest completed M5 timestamp and does not trade an already-existing signal. After the next completed M5 bar, run the dry-run cycle again (or run without --once) and inspect data/live_mt5/audit.jsonl. A signal-producing cycle should reach market-data acquisition, strategy-cycle evaluation, risk decisions for any generated plan, and a DRY_RUN order request.

Only after that should a demo-account execution test be made with:

    python -m trading_system.live_mt5.cli --once --live

Use a demo account and a controlled market window. The live test is intentionally one cycle; it is not a multi-hour backtest.
