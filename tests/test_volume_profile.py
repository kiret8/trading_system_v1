import numpy as np
import pandas as pd

from trading_system.analysis.volume import prepare
from trading_system.analysis.market_profile import _profiles


def frame():
    ts = pd.date_range("2025-01-01", periods=120, freq="15min", tz="UTC")
    close = 1900 + np.sin(np.arange(120) / 8.0)
    return pd.DataFrame({
        "timestamp": ts,
        "open": close - 0.2,
        "high": close + 0.5,
        "low": close - 0.5,
        "close": close,
        "tick_volume": np.full(120, 100.0),
        "is_complete": True,
    })


def test_volume_features_are_causal_for_spike_baseline():
    df = frame()
    out = prepare(df)
    assert out.loc[20, "relative_volume_20"] == 1.0
    assert bool(out.loc[20, "volume_spike"]) is False


def test_prior_session_profile_never_uses_current_session():
    df = frame()
    out = _profiles(df, price_step=0.1, use_volume=True)
    first_session = out.iloc[0]
    assert pd.isna(first_session["prev_poc"])
    later = out[out["session"] > out["session"].min()].iloc[0]
    assert not pd.isna(later["prev_poc"])
