# V33.6 — Full strategy lifecycle coverage

V33.6 wires the three remaining strategies into the same one-setup/one-trade MTF lifecycle:

- Trendline Break: H1/M15 trendline break with minimum 3 touches -> M15 confirmation -> M5 trigger.
- Price Action: H1 or M15 PA origin -> later M15 confirmation -> M5 trigger.
- David Paul Reverse Divergence: public-reference baseline using 89-period EMA trend filter and Stochastic 14-3-3 reverse divergence -> M15 stochastic confirmation -> M5 trigger.

The David Paul component deliberately does not claim to reproduce every proprietary/discretionary rule. Public material describes the setup as trend-following, using an 89-period MA and 14-3-3 stochastic, while some detailed rules are discretionary.

V33.6 remains a research/backtest architecture. Risk is capped at 1% of current equity by the orchestrator, but live trading is not enabled by this package.
