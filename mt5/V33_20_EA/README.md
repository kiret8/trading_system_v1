# V33.20 native MT5 EA

This directory is the native MQL5 execution/test implementation of the Python V33.20 reference system.

## Architecture

Reference system:

D1 -> H4 -> H1 -> M15 -> M5

Strategies:

- David Paul reverse divergence
- Price Action
- Trendline Break

Execution and risk rules to preserve:

- 0.5% default risk, hard capped at 1%
- daily setup-reading window: 00:45-22:45 Europe/Skopje
- weekends closed
- rollover handling for open positions
- scheduled USD high-impact news: T-15/T+15 setup lock
- scheduled USD high-impact news: T-3 forced-close
- multi-target/partial handling where present
- broker-native spread and execution
- account-aware position sizing

## Fundamentals

The Python V33.20 pipeline reads historical scheduled calendar events plus GDELT daily geopolitical context.

Important distinction:

- Fundamental context is a SOFT factor in the current Python implementation.
- It is attached to SMC trade plans as descriptive macro context and score.
- It does NOT hard-block a valid SMC setup because of macro conflict.
- The HARD historical news gate is scheduled USD high-impact news only.
- Non-USD high-impact events are context-only and do not create the setup lock or T-3 forced close.

For MT5 parity, the fundamental data path is split into:
1. native scheduled-news gating for the hard USD high-impact rule;
2. optional imported fundamental-context records for audit and soft context.

## Development rule

The EA is intentionally shipped with trading disabled (InpEnableTrading=false) until Python/MQL5 signal parity is verified.

Migration order:
1. session/risk/execution primitives;
2. exact signal parity for each strategy;
3. historical parity harness;
4. MT5 Strategy Tester on broker real ticks;
5. demo forward test;
6. small live capital.

Do not enable live trading from the bootstrap build.

## MT5 testing

For the definitive tester run, use the broker XAUUSD symbol and the Strategy Tester with Every tick based on real ticks where available. MetaTrader documents this mode as using broker-provided real tick history and notes that spread can vary within a minute.

The current bootstrap EA does not place orders. It is the foundation for the parity implementation.
