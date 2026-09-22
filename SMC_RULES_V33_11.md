# SMC Specification — V33.11

This file is the engineering specification for the SMC strategy. It uses the user's supplied rules as the source of truth for the strategy logic.

## HTF bias
- D1 and H4 structure/bias are read first.
- A setup is rejected when known D1 or H4 direction is opposite to the setup direction.
- Premium/discount is calculated from the latest causal H4 swing high/low, with a D1 fallback.

## Liquidity map
- BSL: previous day high (PDH), previous week high (PWH), equal highs (EQH).
- SSL: previous day low (PDL), previous week low (PWL), equal lows (EQL).
- EQH/EQL can be built from H1 and M15 confirmed pivots.

## Timing
- London killzone: 08:00–11:00 Europe/Skopje local time.
- New York killzone: 14:00–17:00 Europe/Skopje local time.
- Timezone conversion is DST-aware; the engine does not assume a fixed UTC offset for all historical dates.

## LTF sequence
1. Liquidity sweep through BSL/SSL with a return close through the level.
2. MSS/CHoCH in the trade direction.
3. Impulse must form a valid FVG; displacement evidence is required when available.
4. Entry is a limit at the FVG midpoint (50% CE). If no valid FVG exists, the corresponding OB is used at its midpoint.
5. M5 execution is a passive limit touch, not a generic candle-direction trigger.

## Risk and targets
- Stop is immediately beyond the liquidity-sweep extreme (small technical buffer).
- TP1 is the nearest prior confirmed opposing structural level and must be at least 3R.
- TP2 is the next available major HTF liquidity pool and must be beyond TP1.
- Trade plans carry both TP1/TP2 fields. A 50% TP1 partial is a configurable baseline only; it was not specified as an immutable user parameter.

## Implementation note
The implementation is independent and does not copy proprietary LuxAlgo code. Public LuxAlgo documentation describes the relevant concepts separately: market structure (including BOS/CHoCH), order blocks, liquidity/equal highs/lows, imbalances/FVGs, premium/discount zones, and previous highs/lows.
