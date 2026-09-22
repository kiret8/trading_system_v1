from dataclasses import dataclass
from enum import Enum


class DivergenceType(str, Enum):
    REGULAR_BULLISH = "regular_bullish"
    REGULAR_BEARISH = "regular_bearish"
    HIDDEN_BULLISH = "hidden_bullish"
    HIDDEN_BEARISH = "hidden_bearish"


@dataclass(frozen=True)
class DivergenceSignal:
    timeframe: str
    kind: DivergenceType
    confirmed: bool
    strength: float  # 0..100


def reverse_allowed(signal: DivergenceSignal, *, location_ok: bool, structure_ok: bool) -> bool:
    if signal.timeframe not in {"M15", "M5"}:
        return False
    return signal.confirmed and signal.strength >= 70 and location_ok and structure_ok
