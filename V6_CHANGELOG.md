# V6 changes

- Feed-derived completeness metadata for M5/M15/H1/H4/D1.
- D1 no longer assumes 1440 active M1 bars.
- H4/H1/etc. expected counts account for recurring broker session structure learned from the dataset.
- Validator CLI now prints its full report.
- Diagnostics now reports mean completeness.
- Added regression test for D1 completeness.
