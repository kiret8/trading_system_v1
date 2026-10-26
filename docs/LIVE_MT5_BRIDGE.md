# Python V33 -> MT5 Live Bridge

The active deployment is documented in [DEMO_DEPLOYMENT.md](DEMO_DEPLOYMENT.md).

The active `src/trading_system/live_mt5/runner.py` imports the two-strategy deployment runner. Enabled entry strategies are TrendFollowingBreakout and David Paul Reverse only. The three-strategy implementation that included Price Action and Trendline Break is retained as `legacy_runner.py` for rollback/reference only.

The active deployment:
- requires a verified MT5 demo account with an initial balance of $25,000;
- sizes each trade at 0.5% of current equity, with a hard per-trade cap of 1% and a 4% aggregate open-risk limit;
- preserves the existing scheduled high-impact news and session-entry guards;
- keeps broker-side stop loss/take profit orders attached during daily rollover;
- closes bot-managed XAUUSD positions at the Friday 22:45 Europe/Skopje cutoff, subject to terminal connectivity and market order acceptance;
- keeps persistent execution state and JSONL audit records.

The previous runner and its prior rollover stop-removal behavior remain only in `legacy_runner.py`; the active `runner.py` does not call that code.
