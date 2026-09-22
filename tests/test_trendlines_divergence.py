import numpy as np
import pandas as pd

from trading_system.analysis.divergence import detect_divergence
from trading_system.analysis.trendlines import detect_trendlines


def _df(n=80):
    ts = pd.date_range("2025-01-01", periods=n, freq="5min", tz="UTC")
    base = 2000 + np.sin(np.linspace(0, 12, n)) * 10 + np.linspace(0, 3, n)
    return pd.DataFrame({"timestamp": ts, "open": base, "high": base + 1, "low": base - 1, "close": base})


def test_trendlines_require_three_touches():
    out = detect_trendlines(_df(), min_touches=3)
    assert out.empty or (out["touches"] >= 3).all()


def test_divergence_only_m15_m5():
    df = _df()
    assert detect_divergence(df, timeframe="H1").empty
    out = detect_divergence(df, timeframe="M5")
    assert set(out.columns) >= {"timestamp", "timeframe", "kind", "strength", "confirmed"}
