import pandas as pd

from trading_system.strategy_v33.schema import SetupLifecycle, TradePlanV33, STAGES


def test_stage_order_is_semantic_not_lexicographic():
    rows = [
        SetupLifecycle("S1", "smc", "bullish", "H4", "setup", pd.Timestamp("2025-01-01", tz="UTC"), None, None, "ready").__dict__,
        SetupLifecycle("S1", "smc", "bullish", "H4", "confirmation", pd.Timestamp("2025-01-01", tz="UTC"), pd.Timestamp("2025-01-01 01:00", tz="UTC"), None, "confirmed").__dict__,
        SetupLifecycle("S1", "smc", "bullish", "H4", "execution", pd.Timestamp("2025-01-01", tz="UTC"), pd.Timestamp("2025-01-01 01:00", tz="UTC"), pd.Timestamp("2025-01-01 01:15", tz="UTC"), "ready").__dict__,
    ]
    df = pd.DataFrame(rows)
    rank = {stage: i for i, stage in enumerate(STAGES)}
    terminal = df.assign(_stage_rank=df["stage"].map(rank)).sort_values(["setup_id", "_stage_rank"]).groupby("setup_id").tail(1)
    assert terminal.iloc[0]["stage"] == "execution"


def test_execution_rows_have_unique_setup_ids():
    df = pd.DataFrame([
        SetupLifecycle("S1", "smc", "bullish", "H4", "execution", pd.Timestamp("2025-01-01", tz="UTC"), pd.Timestamp("2025-01-01 01:00", tz="UTC"), pd.Timestamp("2025-01-01 01:15", tz="UTC"), "ready").__dict__,
        SetupLifecycle("S2", "smc", "bearish", "H4", "execution", pd.Timestamp("2025-01-02", tz="UTC"), pd.Timestamp("2025-01-02 01:00", tz="UTC"), pd.Timestamp("2025-01-02 01:15", tz="UTC"), "ready").__dict__,
    ])
    execution = df[(df.stage == "execution") & (df.status == "ready")]
    assert execution.setup_id.nunique() == len(execution)
