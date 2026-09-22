# V28 Changelog

- Added `strategies/contracts.py` with explicit strategy contracts.
- Added `strategies/evaluation.py` to evaluate each candidate independently.
- Kept strategy candidate discovery separate from confluence/risk.
- Added strategy-specific readiness states and rejection reasons.
- Added tests covering standalone trendline, supply/demand retest, and reversal prerequisites.
- Fixed timestamp normalization and missing-score handling in the evaluation layer.
- Project test suite passes 71/71 locally.
