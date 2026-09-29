# V33.20 native MT5 EA

Native MQL5 implementation of the V33.20 three-strategy execution system.

## Enabled strategies

- David Paul reverse divergence
- Price Action
- Trendline Break

SMC is intentionally excluded from this EA build.

## Full lifecycle

The EA now runs a persistent causal state machine:

D1/H4 context -> H4/H1/M15 strategy origin -> M15 confirmation -> M5 trigger -> broker-native order.

Pending origins survive across bars instead of recomputing only the latest setup.

## Execution and protection

- Default risk: 0.5% per trade
- Hard risk cap: 1%
- Maximum open V33 positions: 7
- Broker-native volume sizing
- Market execution with configurable deviation
- TP = 2R for all three enabled strategies
- Scheduled USD high-impact news: T-15/T+15 new-entry lock
- Scheduled USD high-impact news: T-3 force-close
- Setup-reading session: 00:45-22:45 Europe/Skopje weekdays
- Weekend: no new setups
- 22:45 Europe/Skopje: remove SL from open V33 positions and persist the original SL
- 00:15 Europe/Skopje: restore the original SL
- If the stored SL is already breached when restoration is due, the EA closes the position rather than restoring an invalid stop
- Position management remains tick-driven even when setup generation is blocked

## Parity

The previous bootstrap used a single latest-origin calculation and reached only 26 native David Paul signals versus 525 Python reference plans in the supplied historical comparison, while Price Action and Trendline were much closer. This build replaces that architecture with persistent pending lifecycles.

The native EA is intentionally causal for live trading: pivot-based origins are only recognized after the right-side bars close. Therefore exact historical row-for-row equality with the Python backfill is not guaranteed.

## News file

The EA reads:

Common\Files\V33_20\news_events.csv

Header:

event_at,currency,impact,scheduled

Only scheduled USD high-impact events create the hard lock and T-3 force close.

## Tester

Execution validation settings:

- Symbol: XAUUSD
- Period: M5
- Model: Every tick based on real ticks
- InpRiskFraction=0.005
- InpEnableTrading=true
- InpRequireNewsData=true
- InpRunNewsSelfTest=false
- InpEnableParityRecording=true

Use a short execution-validation period first. The objective is to verify market orders, SL/TP, news force-close and rollover SL handling before a long historical run.

Keep InpEnableTrading=false for unattended live operation until demo validation is complete.
