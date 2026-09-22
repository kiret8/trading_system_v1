"""V33.x true multi-timeframe strategy lifecycle.

V33.20 uses the explicit causal SMC chain with FVG-origin entry, structural sweep SL buffer, TP1-required minimum-R target semantics, TP3 requiring TP2, and one execution-event candidate selected by the SMC Setup Arbiter.
"""
from .schema import SetupCandidate, SetupLifecycle, TradePlanV33
from .orchestrator import StrategyOrchestratorV33
from .feature_fusion import merge_bar_features, event_flags, normalize_zone_table

__all__ = ["SetupCandidate", "SetupLifecycle", "TradePlanV33", "StrategyOrchestratorV33", "merge_bar_features", "event_flags", "normalize_zone_table"]
