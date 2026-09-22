# V33.11 – Full SMC Rule Chain

V33.11 replaces the previous broad SMC detector with an explicit rule chain based on the user's specified SMC rules.

## SMC lifecycle

D1/H4 HTF structure and bias → H1/M15 liquidity map → Macedonia-local killzone → M15 liquidity sweep → M15 MSS/CHoCH → M15 FVG → 50% FVG limit entry → M5 fill → TP1 nearest prior confirmed opposing structure (must be >= 3R) → TP2 next major HTF liquidity pool.

The engine never trades when known D1/H4 structure is opposite to the setup direction. Premium/discount is measured from the latest causal H4 swing range with a D1 fallback.

The killzones are interpreted in `Europe/Skopje`, so historical CET/CEST changes are handled by timezone rules rather than a fixed UTC offset.

A baseline 50% partial at TP1 is stored in the trade plan metadata; this fraction is configurable and is not treated as a user-specified final parameter.

## Important

This is an independent implementation of the public SMC concepts, not a reproduction of proprietary LuxAlgo code. LuxAlgo's public documentation describes market structure, order blocks, liquidity concepts, imbalances/FVGs, premium/discount zones, and previous highs/lows as separate Price Action Concepts components. See the public docs cited in the project notes.
