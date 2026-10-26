# MT5 demo deployment — two selected strategies

This branch is the isolated deployment branch for the current demo test. It does not replace or merge research experiments into the live-running process.

## Fixed deployment profile

- Instrument: XAUUSD
- Server time: `ICMarkets` timezone profile (GMT+3 during broker DST, GMT+2 otherwise); do not substitute `Europe/Athens` because its seasonal transition dates differ.
- Account: MetaTrader 5 **demo only**
- Starting balance guard: $25,000 (must be set when creating/resetting the demo account with the broker; the program cannot replenish or reset broker balance)
- Per-trade risk: 0.5% of current account equity; the MT5-aware size calculation rounds volume down to the symbol's volume step
- Hard per-trade maximum: 1%
- Aggregate open-risk cap: 4%
- Enabled entry strategies: `TrendFollowingBreakoutStrategy` and `david_paul_reverse_divergence` only
- TrendFollowingBreakout: D1 EMA200 regime/slope filter, completed H4 breakout beyond the preceding 20 H4 bars, initial stop at 2 x H4 ATR(20), and a ratcheting 3 x H4 ATR trailing stop. This strategy has no fixed TP.
- David Paul Reverse: existing V33 implementation, with its existing SL/TP plan.
- News and session: normalized ForexFactory scheduled-event feed is refreshed; new entries fail closed if the scheduled-news dataset is stale or invalid. Entry is blocked during the configured 15-minute pre/post high-impact USD window and outside the existing allowed session. GDELT daily context remains descriptive context where available.
- Daily rollover: existing broker-side SL/TP is **not removed**. There is no rollover SL-removal/restore code in the deployment runner.
- News exits: existing high-impact position exit logic is preserved, including its T-3 cutoff for managed positions.
- Weekend: bot-managed XAUUSD positions are submitted for closure from Friday 22:45 Europe/Skopje time. The terminal/process must remain online and the market must still accept orders at the cutoff; this software cannot guarantee a market order will fill after the broker closes the market.
- Persistence: the deployment has its own `data/live_mt5/state.json` baseline and `data/live_mt5/audit.jsonl` log.
- Safety: startup refuses a non-demo account, a wrong starting-balance baseline, or a login/server mismatch against the saved baseline.

The previous three-strategy live runner is kept as `src/trading_system/live_mt5/legacy_runner.py` for rollback/reference. The active public `runner.py` delegates to the two-strategy implementation in `dual_strategy_runner.py`. **Run only one bot process per deployment/account/magic number**; do not start `legacy_runner.py` or another copy alongside this runner.

## Local validation on Windows

Check that the MT5 terminal is logged into the intended $25,000 demo account. From the deployment branch and repository root, use the project's supported Python 3.12 environment:

```powershell
python -m pip install -e ".[research,dev,mt5]"
python -m pytest -q tests/test_live_mt5.py
python -m pytest -q tests/test_trend_following_breakout.py
python -m trading_system.live_mt5.cli --help
```

The bridge's default mode is dry-run. Validate the terminal connection and event feed before enabling order submission:

```powershell
python -m trading_system.live_mt5.cli --once
```

Only after inspecting `data/live_mt5/audit.jsonl`, verifying strategy/risk/news/SL behavior, and confirming that MT5 is logged into demo, execute one controlled demo cycle:

```powershell
python -m trading_system.live_mt5.cli --once --live
```

A continuous demo run uses `--live` without `--once`:

```powershell
python -m trading_system.live_mt5.cli --live
```

Stop with Ctrl+C. Keep the MT5 terminal and Python process running if Friday flattening and trailing-stop updates are expected to be managed by the bot. A server-side SL stays attached during daily rollover; the process is still required for trailing updates, news exits, and the programmed Friday close.

## Separation from research

Run experiments from a separate Git worktree, with a separate Python environment and separate output directories. Never run research changes from this deployment worktree while the demo process is active. Promote a strategy update only by explicit review, tests and a new deployment commit.
