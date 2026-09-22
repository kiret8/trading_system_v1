# V21 Notes

V21 adds a research-grade order-flow layer without making CVD a hard dependency.

## Historical tick data

MT5 exposes historical ticks through `copy_ticks_range()` and tick records include Bid/Ask/Last/Volume plus flags. The BUY/SELL flags are used only when explicitly present. This matters because some instruments/feeds can have fields or flags that are unavailable. In that case the system records `UNAVAILABLE` or `PARTIAL` rather than fabricating true order flow.

## Recommended rollout

1. Keep the existing 3-year M1/M5/M15/H1/H4/D1 datasets unchanged.
2. Download a small tick sample first (for example 1–3 days) to verify tick-history availability and BUY/SELL flag coverage on the connected XAUUSD feed.
3. Build CVD for the same sample and inspect `cvd_status`, `flow_coverage`, `delta`, and `cvd`.
4. Only after coverage is demonstrated should long historical tick storage be considered. Tick datasets can be much larger than bar datasets.
5. Supply/Demand retests consume CVD as optional confirmation evidence; CVD is not itself an entry rule.


## V22 note: tick-direction flow proxy
If the connected MT5 feed returns zero BUY/SELL flags, do not label the result as verified CVD. V22 adds an explicitly labeled PROXY based on successive Last/mid/Bid/Ask price direction. It can be used as supplementary flow evidence, but it is not aggressor-side CVD.
