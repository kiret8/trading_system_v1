"""Public live runner entry point: two-strategy demo deployment.

The previous three-strategy implementation is retained in legacy_runner.py for
rollback and historical reference only.
"""
from .dual_strategy_runner import LiveConfig, LiveMT5Runner, STRATEGY_NAMES

__all__ = ["LiveConfig", "LiveMT5Runner", "STRATEGY_NAMES"]
